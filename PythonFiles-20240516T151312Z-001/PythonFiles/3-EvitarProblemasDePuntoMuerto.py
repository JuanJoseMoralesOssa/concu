# Importamos el módulo MPI de mpi4py
from mpi4py import MPI

# Creamos un comunicador que agrupa y gestiona la comunicación entre todos los procesos
comm=MPI.COMM_WORLD

# Obtenemos el identificador único (rank) de cada proceso en el comunicador
rank = comm.rank

# Imprimimos el rank del proceso
print("Mi identificacion unica es:" , rank)

# El proceso con rank 1 se encarga de enviar y recibir datos
if rank==1:
    # Preparamos los datos a enviar
    data_send= "a"
    # Definimos el proceso destinatario y el proceso origen para la recepción de datos
    destination_process = 5
    source_process = 5
    
    # Recibimos datos del proceso especificado
    data_received=comm.recv(source=source_process)
    # Enviamos datos al proceso destinatario
    comm.send(data_send,dest=destination_process)

    # Imprimimos la información sobre los datos enviados y recibidos
    print ("Enviando dato %s: " %data_send + "al proceso %d" %destination_process)
    print ("El dato recibido es = %s" %data_received)

# El proceso con rank 5 se encarga de enviar y recibir datos
if rank==5:
    # Preparamos los datos a enviar
    data_send= "b"
    # Definimos el proceso destinatario y el proceso origen para la recepción de datos
    destination_process = 1
    source_process = 1
    
    # Recibimos datos del proceso especificado 
    data_received=comm.recv(source=source_process)

    # Enviamos datos al proceso destinatario
    comm.send(data_send,dest=destination_process)
   
    
    # Imprimimos la información sobre los datos enviados y recibidos
    print ("Enviando dato %s :" %data_send + "al proceso %d" %destination_process)
    print ("El dato recibido es = %s" %data_received)

# Ejecutar con: mpiexec -n 9 python .\3-EvitarProblemasDePuntoMuerto.py