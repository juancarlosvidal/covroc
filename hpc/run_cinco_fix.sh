#!/bin/bash
# AVISO (27-nov-2026): NO usar para las figuras del articulo. Las ejecuciones originales se
# hicieron en el Mac (torch MPS), y la GPU del cluster entrena redes distintas con la misma
# semilla: el AUC plug-in difiere hasta ~0.10 (las bandas k-NN si coinciden, <0.005).
# Rehacerlas en el Mac (2 min por combinacion); ver output/cinco_fix_mac/.
#
# Rehace las bandas k-NN de NHANES con la columna `cinco` corregida (data/cinco_fix/).
#
# Por que: en data/df_{f,m}{,_full}.csv hay 52 sujetos (30 mujeres, 22 hombres) con
# mortstat=0, cinco=1, ocho=0 -- muertos a 5 anos y vivos a 8, imposible. En
# data/cinco_fix/ esos 52 tienen cinco=0 y nada mas cambia (ver la nota de esa carpeta).
#
# Envia tres trabajos (py_knn_bands_real.sh, GPU, <20 min cada uno), que reproducen las
# tres ejecuciones de las que salen las figuras del articulo:
#
#   ksweep    sin pesos   -> Figura 2 (curva "unweighted") y base de los demas graficos
#   ksweep_w  con pesos   -> Figura 2 (curva "weighted")
#   k65       k0=130 controles, k1=78 casos, vecinos >= 60 anos, rejilla 65-80
#             -> panel izquierdo de las Figuras 13-15 del suplemento
#
# Se lanzan las SEIS combinaciones horizonte x sexo, no solo las de 5 anos, a proposito:
# los datos de 3 y 8 anos son identicos a los originales y las semillas solo dependen del
# grupo, asi que esas combinaciones tienen que reproducir output/knn_bands_real_ksweep,
# _ksweep_w y _k65_130_78. Si coinciden, los comandos reconstruidos son los del articulo y
# las de 5 anos son directamente comparables; si no, NO usar las de 5 anos sin revisar.
# El coste extra es despreciable: se ajusta una vez por combinacion y los k salen gratis.
#
# Las opciones se han reconstruido a partir de los CSV de salida de las ejecuciones
# originales (11-oct-2026): lista de k, k0/k1, rango de edades y vecinos, uso de pesos en
# la red y en la banda (N Eff), y orientacion (columna Flipped).
#
# Uso, desde cualquier sitio:
#   bash hpc/run_cinco_fix.sh
#   OUT_ROOT=output/otra_carpeta bash hpc/run_cinco_fix.sh
set -eu
cd "$(dirname "$0")/.."

DATA=${DATA:-data/cinco_fix}
OUT_ROOT=${OUT_ROOT:-output/cinco_fix}

for f in df_f.csv df_m.csv df_f_full.csv df_m_full.csv; do
  [ -f "$DATA/$f" ] || { echo "Falta $DATA/$f -- copia la carpeta data/cinco_fix al cluster"; exit 1; }
done
mkdir -p "$OUT_ROOT"

K_SWEEP=5,10,15,20,30,50,100,200,300,500,1000

# 1. Sin pesos (df_f.csv / df_m.csv no llevan columna de pesos).
sbatch --job-name=cinco_ksweep hpc/py_knn_bands_real.sh "$K_SWEEP" "$OUT_ROOT/knn_bands_real_ksweep" \
  -i "$DATA" --orientation auto

# 2. Con pesos: la red se ajusta con ellos (_full) y la banda tambien (--band_weights).
sbatch --job-name=cinco_ksweep_w hpc/py_knn_bands_real.sh "$K_SWEEP" "$OUT_ROOT/knn_bands_real_ksweep_w" \
  -i "$DATA" -fs _full --band_weights --orientation auto

# 3. Bandas del suplemento: 130 controles y 78 casos (recortado al numero de casos
#    disponibles), vecinos >= 60 anos, rejilla de 65 a 80 anos. La ejecucion original uso
#    --orientation auto (comprobado: con controls-higher el AUC por sujeto sale 1-AUC en
#    los sujetos con la media de casos por encima, y la figura no coincide).
sbatch --job-name=cinco_k65 hpc/py_knn_bands_real.sh "130:78" "$OUT_ROOT/knn_bands_real_k65_130_78" \
  -i "$DATA" --age_min 65 --age_max 80 --neighbour_age_min 60 \
  --orientation auto --subject_auc

echo "Enviados 3 trabajos. Salidas en $OUT_ROOT/. Cuando terminen, trae esa carpeta entera."
