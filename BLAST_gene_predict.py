# conda activate Benchmarking
import numpy as np
import pandas as pd
import sys
import pickle
import os
import time as tm
from functools import partial
import scipy.stats as st
from scipy.stats import wasserstein_distance
import scipy.stats
import copy
from sklearn.model_selection import KFold
import pandas as pd
import multiprocessing
import matplotlib as mpl 
import matplotlib.pyplot as plt
import scanpy as sc
import warnings
warnings.filterwarnings('ignore')

from scipy.spatial import distance_matrix
from sklearn.metrics import matthews_corrcoef
from scipy import stats
import seaborn as sns

from scipy.spatial.distance import cdist
import h5py
from scipy.stats import spearmanr

import time
import sys
import tangram as tg
from os.path import join

def SpaGE_impute(K):
    print ('We run SpaGE for this data\n')
    sys.path.append("/home/wys/Sim2Real-ST/REVISE_old/run_panel/Extenrnal/SpaGE-master/")
    from SpaGE.main import SpaGE
    global RNA_data, Spatial_data, train_gene, predict_gene
    RNA_data = RNA_data.loc[(RNA_data.sum(axis=1) != 0)]
    RNA_data = RNA_data.loc[(RNA_data.var(axis=1) != 0)]

    train = np.array(train_gene[K])
    predict = np.array(predict_gene[K])
    pv = int(len(train)/2)
    Spatial = Spatial_data[train]
    Img_Genes = SpaGE(Spatial, RNA_data.T, n_pv = int(pv), genes_to_predict = predict)
    result = Img_Genes[predict]
    return result

def gimVI_impute(K):
    epoch_num = 20
    print ('We run gimVI for this data\n')
    import scvi
    import scanpy as sc
    from scvi.model import GIMVI
    import torch
    from torch.nn.functional import softmax, cosine_similarity, sigmoid
    global RNA_data_adata, Spatial_data_adata, train_gene, predict_gene
    test_list = np.array(predict_gene[K])
    train_list = np.array(train_gene[K])
    Genes  = list(Spatial_data_adata.var_names)
    rand_gene_idx = [Genes.index(x) for x in test_list]
    n_genes = len(Genes)
    rand_train_gene_idx = sorted(set(range(n_genes)) - set(rand_gene_idx))
    rand_train_genes = np.array(Genes)[rand_train_gene_idx]
    rand_genes = np.array(Genes)[rand_gene_idx]
    spatial_data_partial = Spatial_data_adata[:, rand_train_genes]
    sc.pp.filter_cells(spatial_data_partial, min_counts= 0)
    seq_data = copy.deepcopy(RNA_data_adata)
    seq_data = seq_data[:, Genes]
    sc.pp.filter_cells(seq_data, min_counts = 0)
    scvi.data.setup_anndata(spatial_data_partial)
    scvi.data.setup_anndata(seq_data)
    model = GIMI(seq_data, spatial_data_partial)
    model.train(epoch_num, batch_size = 128)
    _, imputation = model.get_imputed_values(normalized = False)
    imputed = imputation[:, rand_gene_idx]
    result = pd.DataFrame(imputed, columns = rand_genes)
    print (test_list ==  rand_genes)
    print (train_list ==  rand_train_genes)
    return result
                       
def novoSpaRc_impute(K):
    print ('We run novoSpaRc for this data\n')
    import novosparc as nc
    global RNA_data, Spatial_data, locations, train_gene, predict_gene
    test_list = np.array(predict_gene[K])
    train_list = np.array(train_gene[K])
    gene_names = np.array(RNA_data.index.values)
    dge = RNA_data.values
    dge = dge.T
    num_cells = dge.shape[0]
    print ('number of cells and genes in the matrix:', dge.shape)

    hvg = np.argsort(np.divide(np.var(dge, axis = 0),np.mean(dge, axis = 0) + 0.0001))
    dge_hvg = dge[:,hvg[-2000:]]

    num_locations = locations.shape[0]

    p_location, p_expression = nc.rc.create_space_distributions(num_locations, num_cells)
    cost_expression, cost_locations = nc.rc.setup_for_OT_reconstruction(dge_hvg,locations,num_neighbors_source = 5,num_neighbors_target = 5)

    insitu_matrix = np.array(Spatial_data[train_list])
    insitu_genes = np.array(Spatial_data[train_list].columns)
    test_genes = np.array(test_list)
    test_matrix = np.array(Spatial_data[test_list])

    markers_in_sc = np.array([], dtype='int')
    for marker in insitu_genes:
        marker_index = np.where(gene_names == marker)[0]
        if len(marker_index) > 0:
            markers_in_sc = np.append(markers_in_sc, marker_index[0])
    cost_marker_genes = cdist(dge[:, markers_in_sc]/np.amax(dge[:, markers_in_sc]),insitu_matrix/np.amax(insitu_matrix))
    alpha_linear = 0.5
    gw = nc.rc._GWadjusted.gromov_wasserstein_adjusted_norm(cost_marker_genes, cost_expression, cost_locations,alpha_linear, p_expression, p_location,'square_loss', epsilon=5e-3, verbose=True)
    sdge = np.dot(dge.T, gw)
    imputed = pd.DataFrame(sdge,index = RNA_data.index)
    result = imputed.loc[test_genes]
    result = result.T
    return result
                       
def SpaOTsc_impute(K):
    print ('We run SpaOTsc for this data\n')
    from spaotsc import SpaOTsc
    global RNA_data, Spatial_data, locations, train_gene, predict_gene
    test_list = np.array(predict_gene[K])
    train_list = np.array(train_gene[K])
    df_sc = RNA_data.T
    df_IS = Spatial_data
    pts = locations
    is_dmat = distance_matrix(pts, pts)
    df_is = df_IS.loc[:,train_list]

    gene_is = df_is.columns.tolist()
    gene_sc = df_sc.columns.tolist()
    gene_overloap = list(set(gene_is).intersection(gene_sc))
    a = df_is[gene_overloap]
    b = df_sc[gene_overloap]

    rho, pval = stats.spearmanr(a, b,axis=1)
    rho[np.isnan(rho)]=0
    mcc=rho[-(len(df_sc)):,0:len(df_is)]
    C = np.exp(1 - mcc)
    issc = SpaOTsc.spatial_sc(sc_data = df_sc, is_data = df_is, is_dmat = is_dmat)
    issc.transport_plan(C**2, alpha = 0, rho = 1.0, epsilon = 0.1, cor_matrix = mcc, scaling = False)
    gamma = issc.gamma_mapping
    for j in range(gamma.shape[1]):
        gamma[:,j] = gamma[:,j]/np.sum(gamma[:,j])
    X_pred = np.matmul(gamma.T, np.array(issc.sc_data.values))
    result = pd.DataFrame(data = X_pred, columns = issc.sc_data.columns.values)
    test_genes = test_list
    result = result.loc[:, test_genes]
    return result

def stPlus_impute(K):
    global RNA_data, Spatial_data, outdir, train_gene, predict_gene
    test_list = np.array(predict_gene[K])
    train_list = np.array(train_gene[K])
    save_path_prefix = join(outdir, 'process_file/stPlus-demo')
    if not os.path.exists(join(outdir, "process_file")):
        os.mkdir(join(outdir, "process_file"))
    
    stPlus_res = stPlus(Spatial_data[train_list], RNA_data.T, test_list, save_path_prefix)
    return stPlus_res
                       
def Tangram_impute(K, annotate = None, modes = 'clusters', density = 'rna_count_based'):
    import torch
    from torch.nn.functional import softmax, cosine_similarity, sigmoid
    import tangram as tg
    print ('We run Tangram for this \n' + DataDir)
    global RNA_data_adata, Spatial_data_adata, locations, train_gene, predict_gene
    test_list = predict_gene[K]
    test_list = [x.lower() for x in test_list]
    train_list = train_gene[K]
    spatial_data_partial = Spatial_data_adata[:, train_list]
    train_list = np.array(train_list)
    if annotate == None:
        RNA_data_adata_label = RNA_data_adata
        sc.pp.normalize_total(RNA_data_adata_label)
        sc.pp.log1p(RNA_data_adata_label)
        sc.pp.highly_variable_genes(RNA_data_adata_label)
        RNA_data_adata_label = RNA_data_adata_label[:, RNA_data_adata_label.var.highly_variable]
        sc.pp.scale(RNA_data_adata_label, max_value=10)
        sc.tl.pca(RNA_data_adata_label)
        sc.pp.neighbors(RNA_data_adata_label)
        sc.tl.leiden(RNA_data_adata_label, resolution = 1)
        RNA_data_adata.obs['leiden']  = RNA_data_adata_label.obs.leiden
    else:
        RNA_data_adata.obs['leiden']  = annotate
    tg.pp_adatas(RNA_data_adata, spatial_data_partial, genes=train_list)
    device = torch.device('cuda:0')
    if modes == 'clusters':
        ad_map = tg.map_cells_to_space(RNA_data_adata, spatial_data_partial, device = device, mode = modes, cluster_label = 'leiden', density_prior = density)
        ad_ge = tg.project_genes(ad_map, RNA_data_adata, cluster_label = 'leiden')
    else:
        ad_map = tg.map_cells_to_space(RNA_data_adata, spatial_data_partial, device = device)
        ad_ge = tg.project_genes(ad_map, RNA_data_adata)
    test_list = list(set(ad_ge.var_names) & set(test_list))
    test_list = np.array(test_list)
    pre_gene = pd.DataFrame(ad_ge[:,test_list].X, index=ad_ge[:,test_list].obs_names, columns=ad_ge[:,test_list].var_names)
    return pre_gene


def get_args():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--patient_id", type=str, default="P2CRC")
    parser.add_argument("--part", type=str, default="part1")
    parser.add_argument("--iteration", type=int, default=0)
    parser.add_argument("--source_path", type=str, default="./WSI_Xenium_Panel")
    parser.add_argument("--method", type=str, default="all")
    parser.add_argument("--celltype_col", type=str, default=None)
    
    args = parser.parse_args()
    return args




args = get_args()
patient_id = args.patient_id
part = args.part
iteration = args.iteration
source_path = args.source_path
select_method = args.method
DataDir = f"{source_path}/{patient_id}/cut_{part}/{iteration}"
celltype_col = args.celltype_col
    


RNA_file = f"{DataDir}/real_sc_ref.npz"
Spatial_file = f"{DataDir}/selected_xenium.npz"
location_file = f"{DataDir}/location.npy"

var = pd.read_csv(f"{DataDir}/var.csv", index_col = 0)
sp_obs = pd.read_csv(f"{DataDir}/sp_obs.csv", index_col = 0)
sc_obs = pd.read_csv(f"{DataDir}/sc_obs.csv", index_col = 0)

import scipy.sparse

X = scipy.sparse.load_npz(RNA_file)
RNA_data_adata_raw = sc.AnnData(X=X,var=var, obs=sc_obs)
# cell_num = RNA_data_adata.shape[0]
# cell_num = int(cell_num / 128) * 128
# RNA_data_adata = RNA_data_adata[:cell_num, :]

X = scipy.sparse.load_npz(Spatial_file)
Spatial_data_adata_raw = sc.AnnData(X=X,var=var, obs=sp_obs)
# cell_num = Spatial_data_adata.shape[0]
# cell_num = int(cell_num / 128) * 128
# Spatial_data_adata = Spatial_data_adata[:cell_num, :]


# ###
# import pandas as pd
# def get_mean_expr(adata, cell_tyep_list, celltype_col = "Level1"):
#     """
#     Get mean expression of each cell type in adata.
#     """
#     # sc.pp.normalize_total(adata, target_sum=1e4)
#     # sc.pp.log1p(adata)
#     mean_df = pd.DataFrame(index=adata.var_names, columns=cell_tyep_list)
#     for celltype in mean_df.columns:
#         mean_df[celltype] = adata[adata.obs[celltype_col] == celltype].X.toarray().mean(axis=0)
#     return mean_df

# celltype_col1 = "Level1"
# cell_tyep_list = Spatial_data_adata_raw.obs[celltype_col1].unique()
# sp_mean_df = get_mean_expr(Spatial_data_adata_raw, cell_tyep_list, celltype_col = celltype_col1)
# sc_mean_df = get_mean_expr(RNA_data_adata_raw, cell_tyep_list, celltype_col =celltype_col1)

# import numpy as np
# ct_mean_expr = sp_mean_df / sc_mean_df
# ct_mean_expr.replace(np.inf, 1, inplace=True)
# ct_mean_expr.replace(np.nan, 1, inplace=True)
# print(ct_mean_expr)

# def normalize_across_ct(adata, ct_mean_expr, celltype_col="Level1"):
#     """
#     Normalize expression of each cell type in adata using vectorized operations.
#     """
#     adata = adata.copy()
#     # 获取细胞类型的均值表达矩阵
#     mean_expr_matrix = np.array([ct_mean_expr[cell_type] for cell_type in adata.obs[celltype_col]])
    
#     # 将稀疏矩阵转换为密集矩阵
#     expr_matrix = adata.X.toarray()
    
#     # 按细胞类型进行归一化
#     normalized_expr = expr_matrix / mean_expr_matrix
#     normalized_expr = np.nan_to_num(normalized_expr)
#     import scipy.sparse as sparse
#     normalized_expr = sparse.csr_matrix(normalized_expr)
    
#     # 将归一化后的表达矩阵重新赋值给 adata
#     adata.X = normalized_expr
    
#     return adata

# RNA_data_adata_raw = normalize_across_ct(RNA_data_adata_raw, ct_mean_expr)
# ###



import pickle
with open(f"{DataDir}/train_list.pkl", "rb") as f:
    train_gene = pickle.load(f)
with open(f"{DataDir}/test_list.pkl", "rb") as f:
    predict_gene = pickle.load(f)
    
device = 'GPU'


if celltype_col is None:
    cell_types = ["all"]
else:
    cell_types = sp_obs[celltype_col].unique()
print(cell_types)
# locations = np.load(location_file)

if select_method == "all":
    run_all = True
else:
    run_all = False
run_all = False

methods = ["SpaGE", "Tangram", "gimVI"]
# methods = ["SpaGE"]

from tqdm import tqdm
for select_method in tqdm(methods, desc = "select_method"):
    os.makedirs(f"{DataDir}/{select_method}_impute", exist_ok=True)
    for ct in tqdm(cell_types, desc = "cell_types"):
        if ct != "all":
            RNA_data_adata = RNA_data_adata_raw[RNA_data_adata_raw.obs[celltype_col] == ct].copy()
            Spatial_data_adata = Spatial_data_adata_raw[Spatial_data_adata_raw.obs[celltype_col] == ct].copy()
            if ct == "Mono/Macro":
                ct = "Mono"
            print(ct)
        else:
            RNA_data_adata = RNA_data_adata_raw.copy()
            Spatial_data_adata = Spatial_data_adata_raw.copy()
        
        RNA_data = pd.DataFrame(RNA_data_adata.X.toarray().T, index=RNA_data_adata.var.index)
        Spatial_data = pd.DataFrame(Spatial_data_adata.X.toarray(), columns=Spatial_data_adata.var.index)

        print(RNA_data.shape) # gene * cell
        print(Spatial_data.shape)
        print(RNA_data_adata.shape)
        print(Spatial_data_adata.shape)


        outdir="./WSI_Xenium_Panel"
        outdir=DataDir

        KFOLD = list(range(len(train_gene)))
        fold_num = len(KFOLD)
        # fold_num = 1

        # select_method = "SpaGE"
        # select_method = "SpaOTsc"
        # select_method = "novoSpaRc"
        # select_method = "gimVI"
        # select_method = "Tangram"
        # select_method = "stPlus"

        if run_all or select_method == "SpaGE":
            KFOLD = list(range(len(train_gene)))
            with multiprocessing.Pool(fold_num) as pool:
                result = pd.concat(pool.map(SpaGE_impute, KFOLD), axis = 1)
            result.to_csv(f"{outdir}/SpaGE_impute/{ct}.csv", header = 1, index = 1)

        if run_all or select_method == "Tangram":
            KFOLD = list(range(len(train_gene)))
            with multiprocessing.Pool(5) as pool:
                result = pd.concat(pool.map(Tangram_impute, KFOLD), axis = 1)
            result.to_csv(f"{outdir}/Tangram_impute/{ct}.csv", header = 1, index = 1)

        if run_all or select_method == "gimVI":
            KFOLD = list(range(len(train_gene)))
            with multiprocessing.Pool(2) as pool:
                result = pd.concat(pool.map(gimVI_impute, KFOLD), axis = 1)
            result.to_csv(f"{outdir}/gimVI_impute/{ct}.csv", header = 1, index = 1)

print("Finish")


    # if run_all or select_method == "SpaOTsc":
    #     KFOLD = list(range(len(train_gene)))
    #     with multiprocessing.Pool(fold_num) as pool:
    #         result = pd.concat(pool.map(SpaOTsc_impute, KFOLD), axis = 1)
    #     result.to_csv(outdir + "/SpaOTsc_impute.csv", header = 1, index = 1)

    # if run_all or select_method == "novoSpaRc":
    #     KFOLD = list(range(len(train_gene)))
    #     with multiprocessing.Pool(fold_num) as pool:
    #         result = pd.concat(pool.map(novoSpaRc_impute, KFOLD), axis = 1)
    #     result.to_csv(outdir + "/novoSpaRc_impute.csv", header = 1, index = 1)


    # if run_all or select_method == "stPlus":
    #     from stPlus import *
    #     KFOLD = list(range(len(train_gene)))
    #     result = pd.DataFrame()
    #     for n in KFOLD:
    #         tmp = stPlus_impute(n)
    #         result = pd.concat([result, tmp], axis=1)
    #     result.to_csv(outdir +  '/stPlus_impute.csv',header = 1, index = 1)

# if __name__ == "__main__":
#     args = get_args()
#     main(args)
#     print("Finish")


