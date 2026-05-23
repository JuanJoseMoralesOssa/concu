from mpi4py import MPI
import numpy as np
import time

# Inicializa el comunicador MPI
comm = MPI.COMM_WORLD
# Obtiene el tamaño del comunicador (número de procesos)
size = comm.Get_size()
# Obtiene el rango del proceso actual (ID del proceso)
rank = comm.Get_rank()

if rank == 0:
    start_time = time.time()

    # Solo el proceso root (rank 0) ejecuta este bloque
    # Define el número de filas y columnas de la matriz
    a_rows, a_cols = 13, 479
    # Inicializa una matriz de ceros con las dimensiones definidas
    a = np.zeros((a_rows, a_cols))
    # Rellena la matriz con valores específicos
    for r in range(a_rows):
        for c in range(a_cols):
            a[r, c] = (r**2 + 1) * (c + 1)

    # Inicializa un vector con valores de 0 a (a_cols - 1)
    v = np.arange(0, a_cols)
    # Inicializa el vector resultado con ceros
    v_result = np.zeros(v.shape)

    # Calcula la partición por filas de la matriz
    nrows_per_rank = a_rows // size
    # Ajusta el número de filas para el primer proceso en caso de que no sea divisible perfectamente
    nrows_first_rank = a_rows - (size - 1) * nrows_per_rank

    # Crea un array que almacena el tamaño de las porciones para cada proceso
    scatter_sizes = np.ones(size, dtype=int) * nrows_per_rank
    # Ajusta el tamaño para el primer proceso
    scatter_sizes[0] = nrows_first_rank
    # Inicializa el array que almacena las posiciones iniciales de las porciones
    scatter_pos = np.zeros(size, dtype=int)
    for i in range(1, size):
        scatter_pos[i] = scatter_pos[i - 1] + scatter_sizes[i - 1]
    # Ajusta las posiciones y tamaños a términos de elementos en lugar de filas
    scatter_pos *= a_cols
    scatter_sizes *= a_cols

    # Imprime las posiciones y tamaños para depuración
    print(scatter_pos, scatter_sizes)
else:
    # Inicialización de variables en otros procesos
    a = None
    a_cols = None
    scatter_sizes = None
    scatter_pos = None
    v = None

# Scatter para que cada proceso sepa el tamaño de la matriz que va a recibir
my_size = comm.scatter(scatter_sizes, root=0)

# Broadcast para que cada proceso sepa el número de columnas de la matriz
a_cols = comm.bcast(a_cols, root=0)

# Broadcast para que cada proceso tenga el vector por el que se multiplica la matriz
v = comm.bcast(v, root=0)

# Inicialización de la porción de la matriz que recibirá cada proceso
my_slice = np.zeros(my_size, dtype=float).reshape(my_size // a_cols, a_cols)

# Scatterv para que cada proceso tenga la porción de la matriz que le corresponde
if rank == 0:
    a_flatten = a.flatten()
    print(a_flatten, 'flatten')
else:
    a_flatten = None
comm.Scatterv([a_flatten, scatter_sizes, scatter_pos, MPI.DOUBLE], my_slice)

# Cada proceso realiza la multiplicación de su porción de la matriz con el vector
my_product = my_slice.dot(v)

# Gather para ensamblar en el root el vector con los resultados parciales de cada proceso
v_result = comm.gather(my_product, root=0)

if rank == 0:
    # El proceso root aplana el resultado
    v_result = np.concatenate(v_result)
    # Imprime el resultado distribuido
    print("distributed result", v_result)
    # Imprime el tiempo de ejecución
    end_time = time.time()
    print("Execution time with MPI:", end_time - start_time)
    # Imprime el resultado directo para comparación
    print("direct result     ", a.dot(v))
