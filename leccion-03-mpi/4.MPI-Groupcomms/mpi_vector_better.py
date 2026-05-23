from mpi4py import MPI
import numpy as np
from time import time

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
ntasks = comm.Get_size()

n = 9

v = np.random.random(n) if rank==0 else None

local_n = np.array([0])
total = np.array([0.])
vector_tamano=np.zeros(ntasks);
vector_starts=np.zeros(ntasks);

if rank==0:
    local_n = np.array([n/ntasks])
    for i in range(0,ntasks):
        # ------------------------
        vsize  = local_n
        vstart = i*local_n
        # -------------------------
        if i==ntasks-1:
            vsize=n-np.sum(vector_tamano)
        vend   = vstart+vsize
        vector_tamano[i]=vsize
        vector_starts[i]=vstart
        
#comm.Bcast(local_n, root=0) #TM
my_size=comm.scatter(vector_tamano,root=0)
#local n es lo mismo que my size
local_v = np.zeros(my_size)

comm.Scatterv([v, vector_tamano,vector_starts,MPI.DOUBLE], local_v, root=0)
local_sum = np.sum(local_v)
comm.Reduce([local_sum, MPI.DOUBLE], total, op = MPI.SUM)

if rank==0:
    print "single sum       ", np.sum(v)
    print "distributed sum", total
    print "sizes",vector_tamano
    print "start", vector_starts