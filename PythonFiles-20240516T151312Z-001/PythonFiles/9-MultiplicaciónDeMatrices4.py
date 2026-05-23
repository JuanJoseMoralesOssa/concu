from mpi4py import MPI
import numpy as np

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

# Dimensiones de las matrices
N = 12000  # Número de filas de A
M = 12000  # Número de columnas de A y número de filas de B
P = 12000   # Número de columnas de B

# Proceso maestro tiene la matriz A completa
if rank == 0:
    # Aquí asumimos que A ya está definida
    np.random.seed(1)
    A = np.random.randint(-10,10,(N, M))
    B = np.random.randint(-10, 10, (M, P))
else:
    A = None
    B = np.empty((M, P), dtype='int')  # Prepara un contenedor para B en otros procesos

# Broadcast de la matriz B a todos los procesos
B = comm.bcast(B, root=0)

# Dividir y distribuir la matriz A
row_start = rank * (N // size) + min(rank, N % size)
row_end = (rank + 1) * (N // size) + min(rank + 1, N % size)

if rank == 0:
    # El proceso maestro envía las secciones de A a cada proceso
    for i in range(1, size):
        start = i * (N // size) + min(i, N % size)
        end = (i + 1) * (N // size) + min(i + 1, N % size)
        comm.Send(A[start:end, :], dest=i)
    A_local = A[row_start:row_end, :]
else:
    # Los demás procesos reciben su sección de A
    A_local = np.empty((row_end - row_start, M), dtype='int')
    comm.Recv(A_local, source=0)

# Cada proceso realiza la multiplicación de su parte de la matriz A con la matriz B
C_local = np.dot(A_local, B)

# Reunimos todas las partes en el proceso maestro
C = None
if rank == 0:
    C = np.empty((N, P), dtype='int')

comm.Gather(C_local, C, root=0)

# Proceso maestro imprime el resultado
if rank == 0:
    print("Matriz resultante:")
    print(C)

#mpiexec -n 5 python .\9-MultiplicaciónDeMatrices4.py