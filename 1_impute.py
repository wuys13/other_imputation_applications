# conda activate Benchmarking
import numpy as np
import pandas as pd
import sys
import os
import scanpy as sc
import warnings
import yaml

warnings.filterwarnings('ignore')

import scipy.sparse

################################
# imputation 方法：SpaGE / gimVI / Tangram
################################

def SpaGE_impute(RNA_data, Spatial_data):
    """
    使用 SpaGE 对 ST 位置 impute 基因表达。
    - RNA_data: DataFrame, 行=基因, 列=SC 细胞
    - Spatial_data: DataFrame, 行=ST 位置, 列=基因
    返回：DataFrame, 行=ST 位置, 列=所有基因
    """
    print('We run SpaGE for this data\n')
    sys.path.append("/home/wys/Sim2Real-ST/REVISE_old/run_panel/Extenrnal/SpaGE-master/")
    from SpaGE.main import SpaGE

    # 过滤掉在 sc 中表达全 0 或方差为 0 的基因
    RNA_use = RNA_data.loc[(RNA_data.sum(axis=1) != 0)]
    RNA_use = RNA_use.loc[(RNA_use.var(axis=1) != 0)]

    # 训练基因：ST 和 SC 共同基因，且在 RNA_use 中存在
    common_genes = [g for g in Spatial_data.columns if g in RNA_use.index]
    common_genes = np.array(common_genes)

    if len(common_genes) == 0:
        raise ValueError("No common genes between ST and SC for SpaGE.")

    pv = int(len(common_genes) / 2)
    Spatial_train = Spatial_data[common_genes]

    # 预测所有 SC 基因（在 RNA_use 里）
    predict_genes = np.array(RNA_use.index.tolist())

    Img_Genes = SpaGE(
        Spatial_train,
        RNA_use.T,           # cells × genes
        n_pv=int(pv),
        genes_to_predict=predict_genes
    )
    # Img_Genes 行=ST 位置，列=预测基因
    result = Img_Genes[predict_genes]
    return result


def gimVI_impute(RNA_adata, ST_adata):
    """
    使用 gimVI 对 ST 位置 impute 所有 SC 基因的表达。
    - RNA_adata: SC AnnData，包含所有 SC 基因
    - ST_adata: ST AnnData，只包含 ST 基因（即 common genes）
    返回：DataFrame, 行=ST 位置, 列=所有 SC 基因
    """
    epoch_num = 20
    print('We run gimVI for this data\n')
    import scvi
    from scvi.model import GIMVI

    Genes = list(RNA_adata.var_names)

    # spatial_data_partial = ST（stage 0 已经 subset 到 common genes）
    spatial_data_partial = ST_adata.copy()
    sc.pp.filter_cells(spatial_data_partial, min_counts=0)

    # seq_data = SC with ALL genes
    seq_data = RNA_adata.copy()
    sc.pp.filter_cells(seq_data, min_counts=0)

    scvi.data.setup_anndata(spatial_data_partial)
    scvi.data.setup_anndata(seq_data)

    model = GIMVI(seq_data, spatial_data_partial)
    model.train(epoch_num, batch_size=128)

    _, imputation = model.get_imputed_values(normalized=False)
    # imputation: ST cells × all SC genes
    result = pd.DataFrame(imputation, columns=Genes, index=spatial_data_partial.obs_names)
    return result


def Tangram_impute(RNA_adata, ST_adata):
    """
    使用 Tangram 把 SC 映射到 ST 空间，并在 ST 位置 impute 基因表达。
    返回：DataFrame, 行=ST 位置, 列=所有基因（SC 基因 ∩ ad_ge.var_names）
    """
    print('We run Tangram for this data\n')
    import torch
    import tangram as tg

    # 使用共同基因做映射
    common_genes = ST_adata.var_names.intersection(RNA_adata.var_names)
    train_genes = list(common_genes)
    if len(train_genes) == 0:
        raise ValueError("No common genes between ST and SC for Tangram.")

    st_partial = ST_adata[:, train_genes].copy()

    # 为 Tangram 准备 RNA 端（加上 leiden cluster）
    rna_label = RNA_adata[:, train_genes].copy()
    sc.pp.normalize_total(rna_label)
    sc.pp.log1p(rna_label)
    sc.pp.highly_variable_genes(rna_label)
    rna_label = rna_label[:, rna_label.var.highly_variable]
    sc.pp.scale(rna_label, max_value=10)
    sc.tl.pca(rna_label)
    sc.pp.neighbors(rna_label)
    sc.tl.leiden(rna_label, resolution=1)
    RNA_adata.obs['leiden'] = rna_label.obs['leiden']

    tg.pp_adatas(RNA_adata, st_partial, genes=train_genes)

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(f"Tangram device: {device}")

    ad_map = tg.map_cells_to_space(
        RNA_adata,
        st_partial,
        device=device,
        mode='clusters',
        cluster_label='leiden',
        density_prior='rna_count_based'
    )
    ad_ge = tg.project_genes(ad_map, RNA_adata, cluster_label='leiden')

    # 预测所有 SC 基因（与 ad_ge.var_names 的交集）
    sc_all_genes = list(RNA_adata.var_names)
    predict_genes = list(set(ad_ge.var_names) & set(sc_all_genes))
    predict_genes = np.array(predict_genes)

    mat = ad_ge[:, predict_genes].X
    if hasattr(mat, "toarray"):
        mat = mat.toarray()

    result = pd.DataFrame(
        mat,
        index=ad_ge.obs_names,          # ST 位置
        columns=predict_genes
    )
    return result


################################
# 主流程：读取 npz，跑 3 个方法，输出 h5ad
################################

def get_args():
    import argparse
    parser = argparse.ArgumentParser()
    
    parser.add_argument("--source_path", type=str, default="./data")
    parser.add_argument("--outdir", type=str, default="./results/P2CRC")
    parser.add_argument("--methods", type=str, default="SpaGE,Tangram,gimVI",
                        help="Comma separated: SpaGE,Tangram,gimVI")
    parser.add_argument("--cell_type", default=None, help="Cell type column name")
    parser.add_argument(
        "--marker_yaml",
        type=str,
        default=None,
        help="YAML file containing selected_marker_genes; if exists, only keep overlap genes"
    )
    return parser.parse_args()


def main():
    args = get_args()
    source_path = args.source_path
    outdir = args.outdir
    methods = [m for m in args.methods.split(",") if m]

    if args.cell_type is not None:
        data_dir = f"{source_path}/{args.cell_type}"
        outdir = f"{outdir}/{args.cell_type}"
    else:
        data_dir = source_path

    os.makedirs(outdir, exist_ok=True)

    print(f"DataDir: {data_dir}")
    print(f"Output dir: {outdir}")
    print(f"Methods: {methods}")

    # 读 npz + meta (separate var files for SC and ST)
    rna_file = f"{data_dir}/real_sc_ref.npz"
    st_file = f"{data_dir}/selected_xenium.npz"

    sc_var = pd.read_csv(f"{data_dir}/sc_var.csv", index_col=0)
    sp_var = pd.read_csv(f"{data_dir}/sp_var.csv", index_col=0)
    sp_obs = pd.read_csv(f"{data_dir}/sp_obs.csv", index_col=0)
    sc_obs = pd.read_csv(f"{data_dir}/sc_obs.csv", index_col=0)

    X_sc = scipy.sparse.load_npz(rna_file)
    X_st = scipy.sparse.load_npz(st_file)

    rna_adata = sc.AnnData(X=X_sc, var=sc_var.copy(), obs=sc_obs.copy())
    st_adata = sc.AnnData(X=X_st, var=sp_var.copy(), obs=sp_obs.copy())
    
    print("\nOriginal SC AnnData:")
    print(rna_adata)
    print("\nOriginal ST AnnData:")
    print(st_adata)


    # 准备给 SpaGE 用的 DataFrame（gene × cell）
    RNA_data_df = pd.DataFrame(
        rna_adata.X.toarray().T,
        index=rna_adata.var_names
    )
    Spatial_data_df = pd.DataFrame(
        st_adata.X.toarray(),
        columns=st_adata.var_names
    )

    # 读取 marker YAML，并提取基因集合（如果文件存在）
    marker_genes = None
    if args.marker_yaml is not None and os.path.isfile(args.marker_yaml):
        try:
            with open(args.marker_yaml, "r") as f:
                marker_cfg = yaml.safe_load(f)
            selected = marker_cfg.get("selected_marker_genes", {})

            genes_set = set()
            if isinstance(selected, dict):
                # 默认把所有 cell type 的 marker 基因并到一起
                for v in selected.values():
                    if isinstance(v, list):
                        genes_set.update(v)

            if genes_set:
                marker_genes = set(str(g) for g in genes_set)
                print(f"Loaded {len(marker_genes)} marker genes from {args.marker_yaml}")
            else:
                print(f"No marker genes found in {args.marker_yaml}, will keep all genes.")
        except Exception as e:
            print(f"Failed to read marker yaml {args.marker_yaml}: {e}")
            marker_genes = None
    else:
        if args.marker_yaml is not None:
            print(f"Marker yaml file not found: {args.marker_yaml}, will keep all genes.")
    print(marker_genes)

    # 逐方法运行并输出
    for method in methods:
        print("\n" + "=" * 60)
        print(f"Running method: {method}")
        print("=" * 60)

        if method == "SpaGE":
            res_df = SpaGE_impute(RNA_data_df, Spatial_data_df)
        elif method == "Tangram":
            res_df = Tangram_impute(rna_adata, st_adata)
        elif method == "gimVI":
            res_df = gimVI_impute(rna_adata, st_adata)
        else:
            print(f"Unknown method: {method}, skip.")
            continue
        print(res_df.shape)
        
        # 行对齐 ST obs_names
        if not res_df.index.equals(st_adata.obs_names):
            res_df = res_df.reindex(st_adata.obs_names)

        # 如果有 marker_genes，则只保留与之有 overlap 的基因
        if marker_genes is not None:
            overlap_genes = [g for g in res_df.columns if g in marker_genes]
            if len(overlap_genes) > 0:
                print(f"Using {len(overlap_genes)} / {len(res_df.columns)} genes overlapping with marker list.")
                res_df = res_df[overlap_genes]
            else:
                print("No overlap between imputed genes and marker genes, keep all genes.")

        adata_impute = sc.AnnData(
            X=res_df.values,
            obs=st_adata.obs.copy(),
            var=pd.DataFrame(index=res_df.columns)
        )
        print(adata_impute)

        out_path = os.path.join(outdir, f"{method}_impute_all.h5ad")
        adata_impute.write(out_path)
        print(f"{method} imputation saved to: {out_path}")
        print(f"shape: {adata_impute.shape}")

    print("\nAll done.")


if __name__ == "__main__":
    main()