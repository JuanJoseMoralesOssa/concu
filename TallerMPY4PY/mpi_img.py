from mpi4py import MPI
import numpy as np
from skimage import io
import matplotlib.pyplot as plt

# Inicializa el comunicador MPI
comm = MPI.COMM_WORLD
# Obtiene el tamaño del comunicador (número de procesos)
size = comm.Get_size()
# Obtiene el rango del proceso actual (ID del proceso)
rank = comm.Get_rank()

if rank == 0:
    # Solo el proceso root (rank 0) ejecuta este bloque

    # Lee la imagen y la convierte a enteros
    img = io.imread("./pumpkin.jpg").astype(int)
    nbands = size
    # Divide la imagen en bandas horizontales
    band_size = img.shape[0] // nbands
    bands_start = np.arange(nbands) * band_size
    bands_end = bands_start + band_size
    # Asegura que la última banda incluya el resto de las filas
    bands_end[-1] = img.shape[0]

    # Calcula el número de columnas de la imagen
    ncols = img.shape[1]
    # Calcula los inicios y finales de las bandas en términos de elementos
    fstarts = bands_start * ncols
    fends = bands_end * ncols
    fsizes = fends - fstarts
    print(fsizes)
else:
    # Inicialización de variables en otros procesos
    img = None
    fstarts = None
    fsizes = None
    ncols = None

# Broadcast del número de columnas para que todos los procesos tengan esta información
ncols = comm.bcast(ncols, root=0)

# Scatter para determinar el tamaño de elementos de la banda para cada proceso
my_size = int(comm.scatter(fsizes, root=0))
my_nrows = my_size // ncols
# Inicializa el arreglo para la porción de la imagen que recibirá cada proceso
my_band = np.zeros(my_size, dtype=int)

# Scatterv para distribuir las bandas de la imagen
if rank == 0:
    img_flat = img.flatten()
    print(img_flat)
else:
    img_flat = None

comm.Scatterv([img_flat, fsizes, fstarts, MPI.LONG], my_band)
# Reorganiza my_band en una matriz de nrows por ncols
my_band = my_band.reshape(my_nrows, ncols)

# Iteraciones del filtro de promedio
for k in range(5):
    if rank == 0:
        print("iter", k)

    # Inicializa las líneas de borde con ceros
    previous_lastline = np.zeros(ncols, dtype=int)
    next_topline = np.zeros(ncols, dtype=int)

    my_topline = my_band[0]
    my_lastline = my_band[-1]

    # Añade filas de ceros al principio y al final para el procesamiento
    new_band = np.vstack((np.zeros((1, ncols)), my_band,
                         np.zeros((1, ncols)))).astype(int)
    rnew_band = np.zeros(new_band.shape, dtype=int)

    # Comunicación de bordes entre procesos
    if rank > 0:
        # Envia my_topline al proceso anterior
        comm.Send(my_topline, dest=rank-1)
    if rank < size - 1:
        # Recibe next_topline del proceso siguiente
        comm.Recv(next_topline, source=rank+1)
        new_band[-1] = next_topline
    if rank < size - 1:
        # Envia my_lastline al proceso siguiente
        comm.Send(my_lastline, dest=rank+1)
    if rank > 0:
        # Recibe previous_lastline del proceso anterior
        comm.Recv(previous_lastline, source=rank-1)
        new_band[0] = previous_lastline

    # Aplicación del filtro de promedio a cada pixel
    for y in range(1, new_band.shape[0] - 1):
        for x in range(1, new_band.shape[1] - 1):
            rnew_band[y, x] = np.mean(new_band[y-1:y+2, x-1:x+2])
    # Actualiza my_band con la banda procesada
    my_band = rnew_band[1:-1]

# Gather para reunir las bandas procesadas en el proceso root
comm.Gatherv(my_band.flatten(), [img_flat, fsizes, fstarts, MPI.LONG])

if rank == 0:
    # Reorganiza img_flat en una matriz de la forma original
    img = img_flat.reshape((img.shape[0], img.shape[1])).astype(np.uint8)
    # Guarda la imagen procesada
    io.imsave("pumpkin-processed.jpg", img)
    print("saved img", img.shape)
