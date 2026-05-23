from mpi4py import MPI
import numpy as np
from time import time
import socket

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
ntasks = comm.Get_size()
t_start = time();
print "ALL: this is rank", rank, "out of", ntasks, "running on", MPI.Get_processor_name();

if rank == 0:
    r = np.random.randint(10)
    print "MASTER: random is", r
    for i in range(1,ntasks):
        comm.send(r, dest=i)
    for i in range(1,ntasks):
        ri = comm.recv(source=i)
        print "MASTER: received",ri,"from",i
    print "elapsed time", time()-t_start
else:
    rr = comm.recv(source=0)
    sr = rr + 10*rank
    comm.send(sr, dest=0)