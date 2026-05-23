from mpi4py import MPI
import numpy as np
from time import time, sleep

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
ntasks = comm.Get_size()

n = 10000000
v = None

def vector_sum(v):
    sleep(10)
    return np.sum(v)

if rank==0:
    time_start = time()
    v = np.random.randint(10, size=n)
    elems_per_task = n/ntasks

    #total = vector_sum(v[0:elems_per_task])
    
    for i in range(1,ntasks):
        # -------------------------
        vsize  = elems_per_task
        vstart = vsize*i
        if i==ntasks-1:
            vsize=n
        # -------------------------
        vend   = vstart+vsize
        
        # ----- MODIFICA EL SIGUIENTE COMANDO ------
        comm.send(v[vstart:vend], dest=i)
    
    
    total = vector_sum(v[0:elems_per_task])# aca es mejor que arriba por que hago la suma depues de enviar
        
    for i in range(1,ntasks):
        task_subtotal = comm.recv(source=i)
        total += task_subtotal

    print "elapsed time ", time()-time_start
    print "distributed total", total
    print "computed    total", np.sum(v)
        
else:
    my_part = comm.recv(source=0)
    comm.send(vector_sum(my_part), dest=0)
        