# Importamos la librería mpi4py que nos permite usar MPI en Python.
from mpi4py import MPI
import time

# Creamos un comunicador que representa un grupo de procesos que pueden comunicarse entre sí.
# COMM_WORLD es el comunicador que incluye todos los procesos que se ejecutan.
comm=MPI.COMM_WORLD

# Cada proceso tiene una "identificación" única dentro del comunicador, conocida como "rank".
# Este "rank" se utiliza para identificar la fuente y el destino en las operaciones de comunicación.
rank = comm.rank

# Imprimimos la identificación única de cada proceso
print("Mi identificacion unica es: " , rank)

# Si el proceso es el de rank 0, envía un dato al proceso con rank 4.
if rank==0:
    data= 10000000  # Definimos el dato a enviar
    destination_process = 4  # Definimos el proceso destino
    #time.sleep(3)
    comm.send(data,dest=destination_process)  # Enviamos el dato
    print("Enviando dato %s " %data + "al proceso %d" %destination_process)  # Imprimimos un mensaje de confirmación
    

# Si el proceso es el de rank 1, envía un dato al proceso con rank 8.
if rank==1:
    data= "Texto"  # Definimos el dato a enviar
    destination_process = 8  # Definimos el proceso destino
    comm.send(data,dest=destination_process)  # Enviamos el dato
    print("Enviando dato %s :" %data + "al proceso %d" %destination_process)  # Imprimimos un mensaje de confirmación

# Si el proceso es el de rank 4, recibe un dato del proceso con rank 0.
if rank==4:
    data=comm.recv(source=0)  # Recibimos el dato
    print("El dato recibido es = %s" %data)  # Imprimimos el dato recibido

# Si el proceso es el de rank 8, recibe un dato del proceso con rank 1.
if rank==8:
    data1=comm.recv(source=1)  # Recibimos el dato
    print("El dato recibido es = %s" %data1)  # Imprimimos el dato recibido

# Para ejecutar este script debes usar el comando mpiexec -n 9 python .\2-ComunicacionPuntoAPunto.py
# Esto creará 9 procesos y ejecutará el script. Los procesos se comunicarán entre sí como se especifica en el script.
