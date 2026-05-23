from mpi4py import MPI
import numpy as np

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

if rank == 0:
    array_to_share = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], dtype='i')
    # Dividir el arreglo en partes lo más iguales posibles
    counts = np.array([len(array_to_share) // size + (1 if x < len(array_to_share) % size else 0) for x in range(size)])
    displs = np.array([sum(counts[:i]) for i in range(size)])
else:
    array_to_share = None
    counts = None
    displs = None

# Broadcast counts y displs a todos los procesos
counts = comm.bcast(counts, root=0)
displs = comm.bcast(displs, root=0)

# Cada proceso necesita un buffer para recibir su parte del arreglo
recvbuf = np.zeros(counts[rank], dtype='i')

comm.Scatterv([array_to_share, counts, displs, MPI.INT], recvbuf, root=0)

print(f"process = {rank} variable shared = {recvbuf}, counts = {counts}, displs = {displs}")