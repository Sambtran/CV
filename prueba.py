import time
import numpy as np
import cv2
blobs_previos = {}      # {id: (cx, cy)}
id_salida1={}
id_entrada1={}
proximo_id    = 0
contador_personas = 0
contador_sube = 0
contador_baja = 0
DIST_MAX      = 50
tiempo_assert= 8
dirx=0
diry=0
contador_frames=0;
LARGO_HISTORIAL = 20    # Frames para promediar el movimiento (suavizado)
UMBRAL_MOVIMIENTO = 2   # Píxeles mínimos para considerar movimiento
historial_posiciones = {}   # {id: [(x,y), (x,y)...]}
start = time.time()
blobs_desaparecidos = {}  # {id: frames_ausente}
MAX_FRAMES_ESPERA = 10    # Cuántos frames esperamos antes de dar por muerto un ID
velocidades_historial = {}  # {id: [lista_de_ultimas_velocidades]}
fps_real = 0
ultimo_tiempo = time.time()
cap = cv2.VideoCapture("mov03.mp4")
# Configurar el archivo de salida
# Obtener propiedades del vídeo original para la grabación
ancho = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
alto = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter('resultado_procesadonormal.mp4', fourcc, fps, (ancho, alto))
def asociar_blobs(previos, actuales):
    global proximo_id
    nuevos = {}
    usados_actuales = set()

    # 1. Intentar emparejar con los que vimos en el frame anterior
    for id_prev, (px, py) in previos.items():
        mejor_id = None
        mejor_dist = DIST_MAX

        for i, (cx, cy) in enumerate(actuales):
            if i in usados_actuales: continue
            dist = np.hypot(cx - px, cy - py)
            if dist < mejor_dist:
                mejor_dist = dist
                mejor_id = i

        if mejor_id is not None:
            nuevos[id_prev] = actuales[mejor_id]
            usados_actuales.add(mejor_id)
            if id_prev in blobs_desaparecidos:
                del blobs_desaparecidos[id_prev]  # Volvió a aparecer, lo quitamos de la lista de espera

    # 2. Gestionar los que NO se emparejaron (posibles desaparecidos)
    for id_prev in previos.keys():
        if id_prev not in nuevos:
            # Si no está en nuevos, es que desapareció en este frame
            blobs_desaparecidos[id_prev] = blobs_desaparecidos.get(id_prev, 0) + 1

            # Si aún no ha pasado el tiempo límite, mantenemos su última posición conocida
            if blobs_desaparecidos[id_prev] < MAX_FRAMES_ESPERA:
                nuevos[id_prev] = previos[id_prev]

    # 3. Solo asignar IDs nuevos a lo que sobre de verdad
    for i, centro in enumerate(actuales):
        if i not in usados_actuales:
            nuevos[proximo_id] = centro
            proximo_id += 1

    return nuevos

# MOG2 aprende el fondo automáticamente
bg_subtractor = cv2.createBackgroundSubtractorMOG2(
    history=200,
    varThreshold=70,      # más alto = menos sensible al ruido
    detectShadows=True   # ignorar sombras
)

kernel = cv2.getStructuringElement(cv2.MORPH_DIAMOND, (1,1))

while cap.isOpened():
    # Calcular tiempo real transcurrido
    tiempo_actual = time.time()
    dt = tiempo_actual - ultimo_tiempo
    ultimo_tiempo = tiempo_actual

    ret, frame = cap.read()
    if not ret:
        break
    altura, anchura = frame.shape[:2]

    tercio_y = altura // 4
    limite_x_izq = anchura // 3
    limite_x_der = (anchura // 3) * 2

    fg_mask = bg_subtractor.apply(frame, learningRate=0.0015)
    cv2.imshow("premascara", fg_mask)

    # Limpieza de ruido
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel)   # elimina puntitos
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel)  # rellena huecos
    cv2.rectangle(fg_mask, (0,0), ((anchura//3)*2, tercio_y-20), 0, -1)

    cv2.imshow("mascara", fg_mask)
    cv2.line(frame, (anchura//3, tercio_y), ((anchura//3)*2, tercio_y), (255, 200, 0), 2)
    if (False):
#   if (False):
        print("falso")
    else:
        #Detectar blobs = personas
        contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        #LOS CONTORNOS COJONES
        centroides_actuales = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if 30 < area < 1000:  # filtra por tamaño — ajusta según tu resolución
                x, y, w, h = cv2.boundingRect(cnt)
                cv2.rectangle(frame, (x,y), (x+w,y+h), (0,255,0), 2)
                puntomediox = x+w//2
                puntomedioy = y + h//2
                centroides_actuales.append((puntomediox, puntomedioy))
                cv2.circle(frame, (puntomediox,puntomedioy), 5, (0,0,255), -1)
        blobs_actuales = asociar_blobs(blobs_previos, centroides_actuales)
        for id_blob, (cx, cy) in blobs_actuales.items():
            # Actualizar historial para suavizar
            if id_blob not in historial_posiciones:
                historial_posiciones[id_blob] = []
            historial_posiciones[id_blob].append((cx, cy))
            if len(historial_posiciones[id_blob]) > LARGO_HISTORIAL:
                historial_posiciones[id_blob].pop(0)

            # Cálculo de dirección suavizada (comparamos con el inicio del historial)
            pos_inicial = historial_posiciones[id_blob][0]
            dx = cx - pos_inicial[0]
            dy = cy - pos_inicial[1]

            direcciones = []
            if abs(dy) > UMBRAL_MOVIMIENTO:
                direcciones.append("Arriba" if dy < 0 else "Abajo")
            if abs(dx) > UMBRAL_MOVIMIENTO:
                direcciones.append("Derecha" if dx > 0 else "Izquierda")

            texto_dir = "-".join(direcciones) if direcciones else "Quieto"
            # --- LÓGICA DE CONTEO AL CRUZAR LA LÍNEA ---
            if len(historial_posiciones[id_blob]) >= 2:
                # Comprobamos si el objeto está dentro de los límites X de la línea dibujada
                if(cy<tercio_y):
                    if limite_x_izq <= cx <= limite_x_der:
                            if id_blob not in id_salida1:
                                # Cruzó de Abajo hacia Arriba (Sube -> Suma)
                                for direction in direcciones:
                                    if(direction == "Abajo"):
                                        contador_personas -= 1
                                        id_salida1[id_blob]= contador_frames
                            if id_blob not in id_entrada1:
                                for direction in direcciones:
                                    if (direction == "Arriba"):
                                        contador_personas += 1
                                        id_entrada1[id_blob]= contador_frames
                                idaeliminare=[]
                                idaeliminars=[]
                                for id in id_entrada1:
                                        framev=id_entrada1[id]
                                        if((contador_frames-framev)>30):
                                            idaeliminare.append(id)
                                for id in id_salida1:
                                        framev = id_salida1[id]
                                        if ((contador_frames - framev) > 30):
                                            idaeliminars.append(id)
                                for idel in idaeliminare:
                                    id_entrada1.pop(idel)
                                for idel in idaeliminars:
                                    id_salida1.pop(idel)
                                idaeliminars.clear()
                                idaeliminare.clear()

            # -------------------------------------------
            # Dibujar info
            color = (0, 255, 0) if texto_dir != "Quieto" else (0, 0, 255)
            cv2.circle(frame, (cx, cy), 4, color, -1)
            cv2.putText(frame, f"ID:{id_blob}", (cx, cy - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
            cv2.putText(frame, texto_dir, (cx, cy + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            if texto_dir != "Quieto":
                cv2.arrowedLine(frame, pos_inicial, (cx, cy), (255, 255, 0), 2, tipLength=0.3)

        #cv2.rectangle(frame, (0, 0), ((anchura // 3) * 2, tercio_y - 20), 0, -1) recatungolo grande
        blobs_previos = blobs_actuales.copy()
        blobs_previos = blobs_actuales.copy()
        cv2.putText(frame, f"contador: {contador_personas}", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        cv2.imshow("Detección", frame)

        #time.sleep(0.5) #para debugin
        out.write(frame)
    contador_frames+=1
    #time.sleep(0.041) #24 frames por segundo si no no da tiempo a ver nada
    start =time.time()
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break


cap.release()