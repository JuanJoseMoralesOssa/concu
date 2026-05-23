from mpi4py import MPI
import numpy as np
from time import time, sleep

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
ntasks = comm.Get_size()

n = 10000
v = None

def vector_sum(v):
    sleep(20)
    return np.sum(v)

if rank==0:
    time_start = time()
    v = np.random.randint(10, size=n)
    elems_per_task = n/ntasks
    for i in range(1,ntasks):
        # ------------------------
        vsize  = elems_per_task
        vstart = i*elems_per_task
        # -------------------------
        if i==ntasks-1:
            vsize=n
        vend   = vstart+vsize
        np_vsize = np.array([vsize]).astype(int)

        # ---- ADICIONA AQUI UN Send PARA ENVIAR EL TAMAnO DE LA PORCION DEL VECTOR QUE SE VA A MANDAR
        comm.Send(np_vsize, dest=i)
        # ---- CAMBIA ESTE Send por un Isend
        comm.Isend(v[vstart:vend], dest=i)
        
        task_subtotal = np.zeros(1).astype(int)

        # ---- SACA ESTE Recv EN UN BUCLE INDEPENDIENTE
    total = vector_sum(v[0:elems_per_task])
    for i in range(1,ntasks):
        comm.Recv(task_subtotal, source=i)
        total += task_subtotal[0]
    print "elapsed time ", time()-time_start
    print "distributed total", total
    print "computed    total", np.sum(v)
        
else:
    my_size = np.zeros(1).astype(int)    
    # ---- ADICIONA AQUI UN Recv PARA OBTENER EL TAMAnO DE LA PORCION DEL VECTOR QUE SE VA A RECIBIR
    comm.Recv(my_size, source=0)
    # ------------------------
    my_part = np.zeros(my_size).astype(int)
    comm.Recv(my_part, source=0)
    #sleep(4)
    comm.Send(vector_sum(my_part).astype(int), dest=0)
        