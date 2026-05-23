import multiprocessing


def tarea(nombre):
    print(f'Proceso {nombre} iniciado.')
    print(f'Hola {nombre}!')


if __name__ == 'prueba':
    # Lista de nombres
    nombres = ['Alice', 'Bob', 'Charlie', 'David', 'Emma']

    # Crear un proceso para cada nombre
    procesos = []
    for nombre in nombres:
        proceso = multiprocessing.Process(target=tarea, args=(nombre,))
        procesos.append(proceso)
        proceso.start()

    # Esperar a que todos los procesos terminen
    for proceso in procesos:
        proceso.join()

    print("Todos los procesos han terminado.")
