import cv2
import mediapipe as mp
import os
import imageio # type: ignore

# Inicializar mediapipe manos
mp_manos = mp.solutions.hands
manos = mp_manos.Hands()

#Inicializar rostro
mp_rostro = mp.solutions.face_mesh
rostro = mp_rostro.FaceMesh()

#Inicializar pose corporal
mp_pose = mp.solutions.pose
pose = mp_pose.Pose()

# Para dibujar puntos y conexiones
mp_dibujo = mp.solutions.drawing_utils

# Abrir camara
camara = cv2.VideoCapture(0)

meme = cv2.imread("BroncoMeme.jpg")

gif = imageio.mimread("sonic.gif")

#Redimensionar meme
meme = cv2.resize(meme, (400, 300))

gif_frames = []

for frame_gif in gif:

    frame_gif = cv2.cvtColor(frame_gif, cv2.COLOR_RGB2BGR)

    frame_gif = cv2.resize(frame_gif, (300, 300))

    gif_frames.append(frame_gif)

frame_actual_gif = 0

while True:

    # Leer el frame
    ret, frame = camara.read()

    # Voltear la imagen horizontalmente
    frame = cv2.flip(frame, 1)

    # Convertir BGR a RGB
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Procesar manos
    resultado = manos.process(rgb)
    resultado_rostro = rostro.process(rgb)
    resultado_pose = pose.process(rgb)

    # Detectar gesto paz
    gesto_paz = False
    boca_abierta = False
    manos_en_cabeza = False

    palmas_detectadas = 0

    # Si detecta manos
    if resultado.multi_hand_landmarks:

        for mano in resultado.multi_hand_landmarks:

            # Dibujar puntos y líneas
            mp_dibujo.draw_landmarks(
                frame,
                mano,
                mp_manos.HAND_CONNECTIONS
            )

            # Obtener puntos de la mano
            puntos = mano.landmark

            # Puntas de los dedos
            puntas = [4, 8, 12, 16, 20]

            # Detectar dedos para gesto paz ✌️
            indice = puntos[8].y < puntos[6].y
            medio = puntos[12].y < puntos[10].y
            anular = puntos[16].y < puntos[14].y
            menique = puntos[20].y < puntos[18].y

            # Distancia horizontal entre indice y menique
            apertura_mano = abs(
                puntos[8].x - puntos[20].x
            )

            # Palma abierta mirando a la camara
            if (
                indice
                and medio
                and anular
                and menique
                and apertura_mano > 0.18
            ):
                palmas_detectadas += 1

        #Detectar dos palmas abiertas
        if palmas_detectadas >= 2:
            gesto_paz = True

    # Si detecta rostro
    if resultado_rostro.multi_face_landmarks:

        for cara in resultado_rostro.multi_face_landmarks:
            
            #Puntos de labios
            labio_superior = cara.landmark[13]
            labio_inferior = cara.landmark[14]
            # Punto aproximado de frente/cabeza
            frente = cara.landmark[10]

            #Distancia entre labios
            distancia_boca =abs(
                labio_superior.y - labio_inferior.y
            )

            #Detectar boca abierta
            if distancia_boca > 0.012:
                boca_abierta = True  

    #Detectar pose corporal
    if resultado_pose.pose_landmarks:

        puntos_pose = resultado_pose.pose_landmarks.landmark

        # Cabeza
        nariz_pose = puntos_pose[0]

        # Muñecas
        mano_izquierda = puntos_pose[15]
        mano_derecha = puntos_pose[16]

        # Detectar manos arriba de cabeza
        if (
            mano_izquierda.y < nariz_pose.y
            or
            mano_derecha.y < nariz_pose.y
        ):

            manos_en_cabeza = True  

    # Mostrar meme SOLO si Sonic no esta activo
    if gesto_paz and not (boca_abierta and manos_en_cabeza):

        if meme is not None:
            cv2.imshow("Meme Activado", meme)
            cv2.moveWindow("Meme Activado", 900, 100)

    else:
        try:
            cv2.destroyWindow("Meme Activado")
        except:
            pass
    
    # Mostrar mensaje boca abierta
    if boca_abierta and manos_en_cabeza:

        if len(gif_frames) > 0:
            cv2.imshow(
                "Sonic Rizz",
                gif_frames[frame_actual_gif]
            )

            cv2.moveWindow("Sonic Rizz", 1000, 100)

            frame_actual_gif += 1

            if frame_actual_gif >= len(gif_frames):
                frame_actual_gif = 0

    else:
        try:
            cv2.destroyWindow("Sonic Rizz")
        except:
            pass

    # Mostrar ventana
    cv2.imshow("Camara Meme", frame)

    # Cerrar con tecla Q
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Liberar camara
camara.release()
cv2.destroyAllWindows()