#gather communication – Chapter 3: Process Based Parallelism
from mpi4py import MPI

comm = MPI.COMM_WORLD
size = comm.Get_size()
rank = comm.Get_rank()
data = (rank+1)**2

data = comm.gather(data, root=0)
if rank == 0:
   print ("rank = %s ...receiving data from other processes" %rank)
   for i in range(size):
      value = data[i]
      print("process %s received %s from process %s" % (rank, value, i))

# Ejecutar como: mpiexec -n 5 python .\7-ComunicacionColectivaGather.py