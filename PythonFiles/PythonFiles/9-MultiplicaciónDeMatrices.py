from mpi4py import MPI
import numpy as np

# Inicializa el comunicador MPI. El comunicador es el objeto que permite la comunicación entre los procesos.
comm = MPI.COMM_WORLD

# Obtiene el número total de procesos disponibles en el comunicador (todos los procesos que están corriendo este script)
size = comm.Get_size()

# Obtiene el ID (o rango) del proceso actual. Cada proceso tendrá un ID único dentro del comunicador (ranging from 0 to size-1).
rank = comm.Get_rank()

# Dimensiones de las matrices
N = 4  # Número de filas de A
M = 3  # Número de columnas de A y número de filas de B
P = 2  # Número de columnas de B

# En el proceso con rango 0 (es decir, el primer proceso), genera dos matrices aleatorias A y B
if rank == 0:
    #A = np.random.rand(N, N)
    A=np.array([[1,2,5],[3,4,6],[1,2,5],[3,4,6]])
    #print(A)
    #B = np.random.rand(N, N)
    B=np.array([[5,6],[7,8],[1,2]])
    #print(B)
    #print(A@B)
else:
    # Para todos los demás procesos, A y B no están definidos todavía
    A = None
    B = None

# Ahora, desde el proceso 0, transmitimos la matriz B a todos los demás procesos
B = comm.bcast(B, root=0)

# Dividimos la matriz A entre los diferentes procesos. Cada proceso recibe una subsección de A. 

A_local=comm.scatter(A, root=0)
#print(A_local)
# Creamos espacio en cada proceso para almacenar los resultados locales de la multiplicación de matrices
C_local = np.zeros((N//size,P))

# Realizamos la multiplicación de matrices en cada proceso. Cada proceso solo multiplica su subsección local de A con B
 
for j in range(N//size):
    for i in range(P):
        for k in range(M):
            C_local[j,i] += A_local[k] * B[k,i]
        
# Recogemos los resultados de la multiplicación de matrices de todos los procesos en el proceso 0
C=comm.gather(C_local,root=0)

# Finalmente, en el proceso 0, imprimimos el resultado de la multiplicación de matrices
if rank == 0:
    #print(np.shape(C))
    C=np.vstack(C)
    print(C)

# Ejecutar con: mpiexec -n 4 python .\9-MultiplicaciónDeMatrices.py