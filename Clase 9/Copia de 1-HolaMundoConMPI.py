# Importar MPI4PY
from mpi4py import MPI

# Obtener el comunicador global
comm = MPI.COMM_WORLD

# Obtener el rango del proceso actual
rank = comm.Get_rank()

# Imprimir un mensaje con el número de proceso
print("Hola, soy el proceso", rank)

# EJECUTARLO USANDO: mpiexec -n 5 python .\1-HolaMundoConMPI.py
