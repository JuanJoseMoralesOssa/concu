from mpi4py import MPI
import numpy as np

comm = MPI.COMM_WORLD

size = comm.Get_size()

rank = comm.Get_rank()

# Cambiando las dimensiones de las matrices
rows_A = 4
cols_A = 3
cols_B = 2

if rank == 0:
    #A = np.random.rand(rows_A, cols_A)
    #B = np.random.rand(cols_A, cols_B)
    #A = np.array([[1,1,1,1],[2,2,2,2],[3,3,3,3]], dtype='float64')
    #B = np.array([[4,4,4,4],[3,3,3,3],[2,2,2,2],[1,1,1,1]], dtype='float64')

    A=np.array([[1,2,5],[3,4,6],[1,2,5],[3,4,6]], dtype='float64')
    B=np.array([[5,6],[7,8],[1,2]], dtype='float64')
else:
    A = None
    B = None

B = comm.bcast(B, root=0)

# Determinando las filas locales de A que cada proceso manejará
rows_A_local = rows_A // size
A_local = np.zeros((rows_A_local, cols_A))

# Dividiendo A entre los procesos
comm.Scatter(A, A_local)

# Creando el espacio para los resultados locales
C_local = np.zeros((rows_A_local, cols_B))

# Realizando la multiplicación de matrices en cada proceso
for i in range(rows_A_local):
    for j in range(cols_B):
        for k in range(cols_A):
            C_local[i, j] += A_local[i, k] * B[k, j]

C = None
if rank == 0:
    C = np.zeros((rows_A, cols_B))

comm.Gather(C_local, C)

if rank == 0:
    print(C)
    print(C.shape)

# mpiexec -n 4 python .\9-MultiplicaciónDeMatrices2.py