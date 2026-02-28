method=SpaGE,Tangram,gimVI
method=Tangram,gimVI
method=gimVI

cell_type=TAM
cell_type=T

cell_type=Fibroblast
method=Tangram

# python 1_impute.py --methods $method --cell_type $cell_type

# method=SpaGE
# cell_types=(TAM T Fibroblast)
# for cell_type in $cell_types; do
#     echo "Running $method for $cell_type"
#     python 1_impute.py --methods $method --cell_type $cell_type
# done

# 跑出所有 cell type 的 marker 基因的 imputation，为了比 TPM 等指标
marker_yaml=./cell_type_marker/1.yaml
python 1_impute.py --methods $method --marker_yaml $marker_yaml

echo "Finished"