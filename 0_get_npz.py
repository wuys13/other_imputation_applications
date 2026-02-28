import os
import scanpy as sc
import numpy as np
from scipy.sparse import issparse, csr_matrix
import scipy.sparse


def get_args():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--st_path", type=str, default="raw_data/P2CRC_Xenium.h5ad")
    parser.add_argument("--sc_path", type=str, default="raw_data/adata_sc_all_reanno.h5ad")
    parser.add_argument("--patient_id", type=str, default="P2CRC",
                        help="Patient ID for filtering SC cells (if patient_id column exists)")
    parser.add_argument("--save_path", type=str, default="./data")
    parser.add_argument("--cell_type", default="Fibroblast", help="Cell type column name") 
    args = parser.parse_args()
    return args


def main(args):

    # Read H5AD files
    sp_adata = sc.read(args.st_path)
    sp_adata.obs['Level1'].replace({"Mono/Macro": "TAM"}, inplace=True)

    save_path = args.save_path
    if args.cell_type is not None:
        sp_adata = sp_adata[sp_adata.obs['Level1'] == args.cell_type]
        save_path = f"{save_path}/{args.cell_type}"
    os.makedirs(save_path, exist_ok=True)


    sc_adata = sc.read(args.sc_path)
    print(sc_adata)
    sc_adata = sc_adata[sc_adata.obs["Patient"] == args.patient_id]

    # Filter genes
    sc.pp.filter_genes(sc_adata, min_cells=10)
    sc.pp.filter_genes(sp_adata, min_cells=10)

    # Subset ST to overlap genes (for ST only), SC keeps ALL its genes
    overlap_genes = list(set(sp_adata.var_names).intersection(set(sc_adata.var_names)))
    sp_adata = sp_adata[:, overlap_genes]

    # Downsample ST cells to multiple of 128
    cell_num = sp_adata.shape[0]
    cell_num = int(cell_num / 128) * 128
    sp_adata = sp_adata[:cell_num, :]

    print(sp_adata)
    print(sc_adata)

    # Ensure sparse CSR
    if not issparse(sp_adata.X):
        sp_adata.X = csr_matrix(sp_adata.X)
    elif not isinstance(sp_adata.X, csr_matrix):
        sp_adata.X = csr_matrix(sp_adata.X)

    if not issparse(sc_adata.X):
        sc_adata.X = csr_matrix(sc_adata.X)
    elif not isinstance(sc_adata.X, csr_matrix):
        sc_adata.X = csr_matrix(sc_adata.X)

    # Save NPZ
    scipy.sparse.save_npz(f"{save_path}/selected_xenium.npz", sp_adata.X)
    scipy.sparse.save_npz(f"{save_path}/real_sc_ref.npz", sc_adata.X)

    # Save metadata (separate var files for SC and ST)
    sp_adata.var.to_csv(f"{save_path}/sp_var.csv")
    sc_adata.var.to_csv(f"{save_path}/sc_var.csv")
    sp_adata.obs.to_csv(f"{save_path}/sp_obs.csv")
    sc_adata.obs.to_csv(f"{save_path}/sc_obs.csv")


if __name__ == "__main__":
    args = get_args()
    main(args)
    print("Finish")
