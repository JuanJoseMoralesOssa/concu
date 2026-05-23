from mpi4py import MPI
import numpy as np
from skimage import io
import matplotlib.pyplot as plt

comm = MPI.COMM_WORLD
size = comm.Get_size()
rank = comm.Get_rank()

if rank==0:
    img = io.imread("pumpkin.jpg").astype(int)
    nbands=size
    band_size = img.shape[0]/nbands
    bands_start = np.arange(nbands)*band_size
    bands_end   = bands_start + band_size
    bands_end[-1] = img.shape[0]

    ncols = img.shape[1]
    fstarts = bands_start * ncols
    fends   = bands_end * ncols
    fsizes  = fends - fstarts
    print fsizes
else:
    img = None
    fstarts = None
    fsizes  = None
    img_flat = None
    ncols = None

ncols = comm.bcast(ncols, root=0)

my_size  = comm.scatter(fsizes,  root=0)
my_nrows = my_size/ncols
my_band = np.zeros(my_size).astype(int)
comm.Scatterv([img, fsizes, fstarts, MPI.LONG], my_band)
my_band = my_band.reshape(my_nrows, ncols)
for k in range(5):
    if rank==0:
        print "iter", k

    previous_lastline = np.empty(ncols).astype(int)
    next_topline      = np.empty(ncols).astype(int)
    my_topline  = my_band[0]
    my_lastline = my_band[-1]
    
    new_band = np.vstack((np.zeros(ncols), my_band, np.zeros(ncols))).astype(int)
    rnew_band = np.zeros(new_band.shape).astype(int)

    if rank>0:
        # envia my_topline al destino adecuado
         comm.Isend(my_topline, rank-1)
        #pass
    if rank<size-1:
        # recibe next_topline del source adecuado
        comm.Recv(next_topline, rank+1)
        new_band[-1]=next_topline
    if rank<size-1:
        # envia my_lastline al destino adecuado
         comm.Isend(my_lastline,rank+1)
        #pass
    if rank>0:
        # recibe previous_lastline del source adecuado
        comm.Recv(previous_lastline,rank-1)
        new_band[0]=previous_lastline

    for y in range(1,new_band.shape[0]-1):
        for x in range(1,new_band.shape[1]-1):
            rnew_band[y,x] = np.mean(new_band[y-1:y+2,x-1:x+2])
    my_band = rnew_band[1:-1]

comm.Gatherv(my_band,[img, fsizes, fstarts, MPI.LONG])

if rank==0:
    io.imsave("pumpkin-processed.jpg", img)
    print "saved img", img.shape