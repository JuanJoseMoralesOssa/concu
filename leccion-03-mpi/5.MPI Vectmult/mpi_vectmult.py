from mpi4py import MPI
import numpy as np

comm = MPI.COMM_WORLD
size = comm.Get_size()
rank = comm.Get_rank()


if rank==0:
    # creamos una matrix y un vector
    a_rows, a_cols = 13,479
    a = np.zeros((a_rows, a_cols))
    for r in range(a_rows):
        for c in range(a_cols):
            a[r,c] = (r**2+1)*(c+1)

    v = np.arange(0,a_cols)
    v_result = np.zeros(v.shape)

    # calculamos la particion por filas de la matriz
    nrows_per_rank  = a_rows / size
    nrows_first_rank = a_rows - (size-1) * nrows_per_rank

    scatter_sizes    = np.ones(size) * nrows_per_rank
    scatter_sizes[0] = nrows_first_rank
    scatter_pos      = np.zeros(scatter_sizes.shape)
    for i in range(scatter_sizes.shape[0]):
        if i==0:
            scatter_pos[i]=0
        else:
            scatter_pos[i] = scatter_pos[i-1] + scatter_sizes[i-1]
    scatter_pos = scatter_pos*a.shape[1]
    scatter_sizes = scatter_sizes*a.shape[1]
    
    print scatter_pos, scatter_sizes
else:
    a = None
    a_cols = None
    scatter_sizes = None
    scatter_pos   = None
    v = None

# --- HAZ UN scatter PARA QUE CADA PROCESO SEPA EL TAMANO DE LA MATRIZ QUE VA A RECIBIR (scatter_sizes)
my_size = comm.scatter(scatter_sizes, root=0)
# --- HAZ UN bcast PARA QUE CADA PROCESO SEPA EL NUMERO DE COLUMNAS QUE TIENEN LA MATRIZ (a_cols)
a_cols=comm.bcast(a_cols, root=0)
#a_cols   = comm.bcast(a_cols, root=0)
# --- HAZ UN bcast PARA QUE CADA PROCESO TENGA EL VECTOR (v) POR EL QUE SE MULTIPLICA LA MATRIZ
#comm.Bcast(v, root=0)
v = comm.bcast(v, root=0)

my_slice = np.zeros(my_size).reshape(my_size/a_cols, a_cols).astype(float)

# --- HAZ UN Scatterv PARA QUE CADA PROCESO TENGA LA PORCION DE LA MATRIZ QUE LE CORRESPONDE
comm.Scatterv([a, scatter_sizes,scatter_pos,MPI.DOUBLE], my_slice, root=0)

my_product = my_slice.dot(v)

# --- HAZ UN gather PARA ENSAMBLAR EN EL ROOT EL VECTOR CON LOS RESULTADOS PARCIALES DE CADA PROCESO
v_result = comm.gather(my_product, root=0)
#comm.Gatherv(my_band,[img, fsizes, fstarts, MPI.LONG])

if rank==0:
    v_result = [j for i in v_result for j in i]
    print "distributed result", v_result
    print "direct result     ", a.dot(v)