from mpi4py import MPI
import numpy as np

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

# Dimensiones de las matrices
N = 10000  # Número de filas de A
M = 10000  # Número de columnas de A y número de filas de B
P = 1000  # Número de columnas de B

# Proceso maestro
if rank == 0:
    # Creamos la matriz B
    B = np.random.randint(-10,10,(M, P))
    #B=np.array([[5,6],[7,8],[1,2]], dtype='float64')
else:
    B = None
#Creamos la matriz A
A = np.random.randint(-10,10,(N, M))

#A=np.array([[1,2,5],[3,4,6],[1,2,5],[3,4,6]], dtype='float64')

# Broadcast de la matriz B a todos los procesos
B = comm.bcast(B, root=0)

# Dividimos la matriz A entre los procesos
# Nota: si N no es divisible por size, algunos procesos recibirán un bloque de A más grande que otros
A_local = np.array_split(A, size)[rank]
print(A_local)
# Cada proceso realiza la multiplicación de su parte de la matriz A con la matriz B
C_local = np.dot(A_local, B)

# Reunimos todas las partes en el proceso maestro
C = comm.gather(C_local, root=0)

# Proceso maestro imprime el resultado
if rank == 0:
    print("Matriz resultante:")
    print(np.vstack(C))  # Juntamos todas las partes en una matriz

#mpiexec -n 4 python .\9-MultiplicaciónDeMatrices3.py