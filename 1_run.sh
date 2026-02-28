method=SpaGE,Tangram,gimVI
method=Tangram,gimVI
method=gimVI

cell_type=TAM
cell_type=T

cell_type=Fibroblast
method=Tangram

# python 1_impute.py --methods $method --cell_type $cell_type

method=SpaGE
cell_types=(TAM T Fibroblast)
for cell_type in $cell_types; do
    echo "Running $method for $cell_type"
    python 1_impute.py --methods $method --cell_type $cell_type
done
echo "Finished"