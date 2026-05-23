# Importamos la biblioteca mpi4py que permite usar MPI en Python
from mpi4py import MPI
# Importamos numpy para la manipulación de arrays
import numpy

# Creamos un comunicador que agrupa y gestiona la comunicación entre todos los procesos
comm = MPI.COMM_WORLD
# Obtenemos el número total de procesos
size = comm.Get_size()
# Obtenemos el identificador único (rank) de cada proceso en el comunicador
rank = comm.Get_rank()

# Definimos el tamaño del array a enviar/recibir
a_size = 1
# Creamos un array de enteros, cada uno multiplicado por el rank del proceso + 1
senddata = (rank+1)*numpy.arange(size,dtype=int)
# Creamos un array vacío para recibir los datos
recvdata = numpy.empty(size*a_size,dtype=int)
# Realizamos una operación Alltoall, que distribuye los datos de todos los procesos a todos los demás
comm.Alltoall(senddata,recvdata)

# Imprimimos el rank del proceso, los datos enviados y los datos recibidos
print(" process %s sending %s receiving %s" %(rank , senddata , recvdata))

# Ejecutar con: mpiexec -n 5 python .\8-ComunicacionColectivaAllToAll.py