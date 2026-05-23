from mpi4py import MPI
import numpy as np
from time import time

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
ntasks = comm.Get_size()

n = 999

v = np.random.random(n) if rank==0 else None

local_n = np.array([0])
total = np.array([0.])

if rank==0:
    local_n = np.array([n/ntasks])
comm.Bcast(local_n, root=0)

local_v = np.zeros(local_n)
comm.Scatter([v, MPI.DOUBLE], local_v, root=0)
local_sum = np.sum(local_v)
comm.Reduce([local_sum, MPI.DOUBLE], total, op = MPI.SUM)

if rank==0:
    print "single sum       ", np.sum(v)
    print "distributed sum", total