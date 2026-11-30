import sys
import os
import time
import pandas as pd
import numpy as np
import joblib
import pyqtgraph as pg
from PyQt6.QtWidgets import (QApplication, QMainWindow, QTabWidget, QWidget, 
                             QVBoxLayout, QHBoxLayout, QLabel, QPushButton, 
                             QFileDialog, QTableWidget, QTableWidgetItem, QComboBox)
from PyQt6.QtGui import QFont, QColor, QBrush

# Importamos también el escáner de sensores
try:
    from processing import cargar_archivo, procesar_dataframe
    from sensor_ble import BLEStreamWorker, BLEScannerWorker
    from config import DEFAULT_SENSOR_ADDRESS, FS
except ImportError:
    print("⚠ ADVERTENCIA: No se pudieron importar todas las funciones.")
    DEFAULT_SENSOR_ADDRESS = "" 
    FS = 50

class VentanaPrincipal(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Interfaz HAR - WT9011DCL (Instrumentación biomédica)")
        self.resize(1100, 750)

        # Variables
        self.worker = None
        self.scanner = None
        self.datos_en_vivo = [] 
        self.buffer_modo_c = [] 
        
        os.makedirs("data/real_time_data", exist_ok=True)
        
        # Cargar modelo
        self.artefacto = None
        ruta_modelo = os.path.join(os.path.dirname(__file__), "..", "models", "har_pipeline.joblib")
        if os.path.exists(ruta_modelo):
            self.artefacto = joblib.load(ruta_modelo)

        # Crear pestañas
        self.tabs = QTabWidget()
        self.setCentralWidget(self.tabs)

        self.tab_modo_a = QWidget()
        self.tab_modo_b = QWidget()
        self.tab_modo_c = QWidget()

        self.tabs.addTab(self.tab_modo_a, "Modo A: Cargar archivo")
        self.tabs.addTab(self.tab_modo_b, "Modo B: Adquisición en vivo")
        self.tabs.addTab(self.tab_modo_c, "Modo C: Tiempo real")

        self.configurar_modo_a()
        self.configurar_modo_b()
        self.configurar_modo_c()
        
    # ==========================================
    # DISEÑO DEL MODO A
    # ==========================================
    def configurar_modo_a(self):
        layout_a = QVBoxLayout()
        
        # Requerimiento: Quitar el texto "Ningún archivo..." (solo queda vacío)
        self.label_a = QLabel("")
        self.label_a.setStyleSheet("font-weight: bold; color: #e67e22; font-size: 14px;")
        
        self.btn_cargar = QPushButton("Cargar y procesar archivo .csv")
        self.btn_cargar.setStyleSheet("padding: 10px; font-weight: bold;")
        self.btn_cargar.clicked.connect(self.abrir_explorador)
        
        self.tabla_resultados = QTableWidget()
        self.tabla_resultados.horizontalHeader().setStretchLastSection(True)
        
        layout_a.addWidget(self.btn_cargar)
        layout_a.addWidget(self.label_a)
        layout_a.addWidget(self.tabla_resultados)
        self.tab_modo_a.setLayout(layout_a)

    # ==========================================
    # DISEÑO DEL MODO B (Buscador de sensores)
    # ==========================================
    def configurar_modo_b(self):
        layout_b = QVBoxLayout()
        
        # Fila de controles
        controles_layout = QHBoxLayout()
        
        self.combo_sensores = QComboBox()
        self.combo_sensores.setMinimumWidth(250)
        self.combo_sensores.addItem("Presiona 'Buscar' para encontrar sensores")
        
        self.btn_buscar = QPushButton("Buscar sensor")
        self.btn_buscar.clicked.connect(self.buscar_sensores)
        
        self.btn_iniciar = QPushButton("Conectar")
        self.btn_iniciar.clicked.connect(self.iniciar_adquisicion_real)
        
        self.btn_detener = QPushButton("Detener y procesar")
        self.btn_detener.clicked.connect(self.detener_y_procesar)
        self.btn_detener.setEnabled(False)
        
        controles_layout.addWidget(self.btn_buscar)
        controles_layout.addWidget(self.combo_sensores)
        controles_layout.addWidget(self.btn_iniciar)
        controles_layout.addWidget(self.btn_detener)
        
        self.label_b_status = QLabel("Estado: desconectado")
        
        # Gráfica Modo B
        self.grafica = pg.PlotWidget(title="Modo B: Señales en tiempo real")
        self.grafica.setBackground('w')
        self.grafica.addLegend()
        self.grafica.showGrid(x=True, y=True)
        
        self.curva_ay = self.grafica.plot(pen=pg.mkPen(color='g', width=2), name="Acel Y (g)")
        self.curva_gx = self.grafica.plot(pen=pg.mkPen(color='b', width=2), name="Giro X (°/s)")
        
        layout_b.addLayout(controles_layout)
        layout_b.addWidget(self.label_b_status)
        layout_b.addWidget(self.grafica)
        self.tab_modo_b.setLayout(layout_b)

    # ==========================================
    # DISEÑO DEL MODO C (Estado a la derecha)
    # ==========================================
    def configurar_modo_c(self):
        # Usamos un QHBoxLayout para dividir la pantalla en Izquierda (Gráfica) y Derecha (Textos)
        layout_c = QHBoxLayout()
        
        # --- Panel Izquierdo: Gráfica ---
        panel_izquierdo = QVBoxLayout()
        self.grafica_c = pg.PlotWidget(title="Modo C: Señales crudas en vivo")
        self.grafica_c.setBackground('w')
        self.grafica_c.addLegend()
        self.grafica_c.showGrid(x=True, y=True)
        
        self.curva_c_ay = self.grafica_c.plot(pen=pg.mkPen(color='g', width=2), name="Aceleracion Y (g)")
        self.curva_c_gx = self.grafica_c.plot(pen=pg.mkPen(color='b', width=2), name="Giro X (°/s)")
        panel_izquierdo.addWidget(self.grafica_c)
        
        # --- Panel Derecho: Estado Actual ---
        panel_derecho = QVBoxLayout()
        panel_derecho.setAlignment(pg.QtCore.Qt.AlignmentFlag.AlignTop)
        
        # Título del panel derecho
        titulo_estado = QLabel("ESTADO ACTUAL")
        titulo_estado.setFont(QFont("Arial", 14, QFont.Weight.Bold))
        
        # Clase y Confianza
        self.label_c_clase = QLabel("Clase: ")
        self.label_c_clase.setFont(QFont("Arial", 20, QFont.Weight.Bold))
        self.label_c_clase.setStyleSheet("color: #2c3e50; padding: 10px;")
        
        self.label_c_confianza = QLabel("Confianza: %")
        self.label_c_confianza.setFont(QFont("Arial", 16, QFont.Weight.Bold))
        self.label_c_confianza.setStyleSheet("color: #27ae60; padding: 10px;")
        
        # Botón para iniciar
        self.btn_iniciar_c = QPushButton("Iniciar sensor en tiempo real")
        self.btn_iniciar_c.clicked.connect(self.iniciar_adquisicion_real)
        self.btn_iniciar_c.setStyleSheet("background-color: #3498db; color: white; font-weight: bold; padding: 10px;")
        
        panel_derecho.addWidget(titulo_estado)
        panel_derecho.addWidget(self.label_c_clase)
        panel_derecho.addWidget(self.label_c_confianza)
        panel_derecho.addSpacing(20)
        panel_derecho.addWidget(self.btn_iniciar_c)
        panel_derecho.addStretch() # Empuja todo hacia arriba
        
        # Agregar ambos paneles al layout principal del Modo C (Izquierda toma 70%, derecha 30%)
        layout_c.addLayout(panel_izquierdo, stretch=7)
        layout_c.addLayout(panel_derecho, stretch=3)
        
        self.tab_modo_c.setLayout(layout_c)

    # ==========================================
    # LÓGICA DEL MODO A
    # ==========================================
    def abrir_explorador(self):
        archivo, _ = QFileDialog.getOpenFileName(self, "Seleccionar archivo", "data/test_samples", "Archivos CSV (*.csv)")
        if archivo:
            self.procesar_archivo(archivo)

    def procesar_archivo(self, ruta_archivo):
        self.label_a.setText(f"Procesando: {os.path.basename(ruta_archivo)}...")
        self.tabla_resultados.setRowCount(0) 
        self.tabla_resultados.setColumnCount(0)
        
        if self.artefacto is None:
            self.label_a.setText("Error: No se cargó el modelo.")
            return

        try:
            df_raw = cargar_archivo(ruta_archivo)
            df_vent = procesar_dataframe(df_raw, window_size=self.artefacto["window_size"], step_size=self.artefacto["step_size"])
            
            caracteristicas = self.artefacto["selected_features"]
            X_sc = self.artefacto["scaler"].transform(df_vent[caracteristicas])
            preds = self.artefacto["model"].predict(X_sc)
            
            columnas = ["Inicio", "Fin"] + caracteristicas + ["Predicción"]
            tiene_etiqueta_real = "movimiento" in df_vent.columns
            
            if tiene_etiqueta_real:
                columnas.append("Etiqueta real")
                
            self.tabla_resultados.setColumnCount(len(columnas))
            self.tabla_resultados.setHorizontalHeaderLabels(columnas)
            
            # Naranja claro para las predicciones
            color_naranja = QBrush(QColor("#FFA500")) 
            
            for i, row in df_vent.iterrows():
                row_position = self.tabla_resultados.rowCount()
                self.tabla_resultados.insertRow(row_position)
                
                self.tabla_resultados.setItem(row_position, 0, QTableWidgetItem(str(int(row["muestra_inicio"]))))
                self.tabla_resultados.setItem(row_position, 1, QTableWidgetItem(str(int(row["muestra_fin"]))))
                
                for j, feat in enumerate(caracteristicas):
                    valor = f"{row[feat]:.2f}"
                    self.tabla_resultados.setItem(row_position, j + 2, QTableWidgetItem(valor))
                
                idx_pred = len(caracteristicas) + 2
                
                # Pintar la predicción de color naranja
                item_pred = QTableWidgetItem(str(preds[i]))
                item_pred.setForeground(color_naranja)
                self.tabla_resultados.setItem(row_position, idx_pred, item_pred)
                
                if tiene_etiqueta_real:
                    self.tabla_resultados.setItem(row_position, idx_pred + 1, QTableWidgetItem(str(row["movimiento"])))
            
            mensaje_final = f"Archivo: {os.path.basename(ruta_archivo)} | Total ventanas: {len(df_vent)}"
            
            if tiene_etiqueta_real:
                from sklearn.metrics import accuracy_score, f1_score
                acc = accuracy_score(df_vent["movimiento"], preds)
                f1 = f1_score(df_vent["movimiento"], preds, average="macro", zero_division=0)
                mensaje_final += f" | Exactitud: {acc:.2%} | F1-Score: {f1:.2f}"
                
            self.label_a.setText(mensaje_final)

        except Exception as e:
            self.label_a.setText(f"Error al procesar: {str(e)}")
            print(f"Error detallado: {e}")

    # ==========================================
    # LÓGICA DE BÚSQUEDA Y SENSOR
    # ==========================================
    def buscar_sensores(self):
        self.combo_sensores.clear()
        self.combo_sensores.addItem("Buscando dispositivos BLE")
        self.btn_buscar.setEnabled(False)
        
        # Usamos tu escáner de sensor_ble.py
        self.scanner = BLEScannerWorker()
        self.scanner.devices_found.connect(self.actualizar_lista_sensores)
        self.scanner.scan_error.connect(self.error_escaneo)
        self.scanner.start()

    def actualizar_lista_sensores(self, dispositivos):
        self.combo_sensores.clear()
        self.btn_buscar.setEnabled(True)
        
        if not dispositivos:
            self.combo_sensores.addItem("No se encontraron sensores")
            return
            
        for nombre, direccion in dispositivos:
            # Guardamos el nombre visible, pero internamente guardamos la MAC
            self.combo_sensores.addItem(f"{nombre} ({direccion})", direccion)
            
    def error_escaneo(self, mensaje):
        self.combo_sensores.clear()
        self.combo_sensores.addItem("Error al buscar")
        self.btn_buscar.setEnabled(True)
        self.label_b_status.setText(mensaje)

    def iniciar_adquisicion_real(self):
        # Obtenemos la MAC seleccionada en la lista
        mac_seleccionada = self.combo_sensores.currentData()
        
        # Si no hay nada seleccionado, intenta con la de config.py
        if not mac_seleccionada:
            mac_seleccionada = DEFAULT_SENSOR_ADDRESS
            
        if not mac_seleccionada:
            self.label_b_status.setText("Error: Selecciona un sensor de la lista o configura config.py")
            return

        self.datos_en_vivo = []
        self.buffer_modo_c = []
        self.curva_ay.setData([], [])
        self.curva_gx.setData([], [])
        self.curva_c_ay.setData([], [])
        self.curva_c_gx.setData([], [])
        
        self.worker = BLEStreamWorker(mac_seleccionada)
        self.worker.sample_received.connect(self.actualizar_grafica)
        self.worker.status_changed.connect(self.actualizar_estado_ble)
        
        self.btn_iniciar.setEnabled(False)
        self.btn_buscar.setEnabled(False)
        self.combo_sensores.setEnabled(False)
        self.btn_iniciar_c.setEnabled(False)
        self.btn_detener.setEnabled(True)
        self.label_b_status.setText("Conectando al sensor")
        
        self.worker.start()

    def actualizar_estado_ble(self, mensaje, conectado):
        self.label_b_status.setText(f"Estado: {mensaje}")
        if "Error" in mensaje or "No se pudo" in mensaje or "desconectado" in mensaje:
            self.btn_iniciar.setEnabled(True)
            self.btn_buscar.setEnabled(True)
            self.combo_sensores.setEnabled(True)
            self.btn_iniciar_c.setEnabled(True)
            self.btn_detener.setEnabled(False)

    def actualizar_grafica(self, muestra):
        self.datos_en_vivo.append(muestra)
        datos_mostrar = self.datos_en_vivo[-300:] 
        
        tiempos = [d[0] for d in datos_mostrar]
        ay_vals = [d[2] for d in datos_mostrar] 
        gx_vals = [d[4] for d in datos_mostrar]
        
        self.curva_ay.setData(tiempos, ay_vals)
        self.curva_gx.setData(tiempos, gx_vals)
        
        self.actualizar_modo_c(muestra)

    def actualizar_modo_c(self, muestra):
        self.buffer_modo_c.append(muestra)
        
        datos_c = self.buffer_modo_c[-150:] 
        self.curva_c_ay.setData([d[0] for d in datos_c], [d[2] for d in datos_c])
        self.curva_c_gx.setData([d[0] for d in datos_c], [d[4] for d in datos_c])
        
        if len(self.buffer_modo_c) >= 150:
            if self.artefacto is not None:
                try:
                    df_temp = pd.DataFrame(self.buffer_modo_c[-150:], columns=["tiempo", "ax", "ay", "az", "gx", "gy", "gz"])
                    df_vent = procesar_dataframe(df_temp, window_size=self.artefacto["window_size"], step_size=self.artefacto["step_size"])
                    
                    if not df_vent.empty:
                        ultima_ventana = df_vent.iloc[[-1]]
                        X_sc = self.artefacto["scaler"].transform(ultima_ventana[self.artefacto["selected_features"]])
                        pred = self.artefacto["model"].predict(X_sc)[0]
                        
                        confianza_str = "N/A"
                        if hasattr(self.artefacto["model"], "predict_proba"):
                            probs = self.artefacto["model"].predict_proba(X_sc)[0]
                            conf = np.max(probs) * 100
                            confianza_str = f"{conf:.1f}%"
                        
                        self.label_c_clase.setText(f"Clase: {pred.upper()}")
                        self.label_c_confianza.setText(f"Confianza: {confianza_str}")
                        
                except Exception as e:
                    print(f"Error procesando ventana en Modo C: {e}")
                    
            self.buffer_modo_c = self.buffer_modo_c[-100:]

    def detener_y_procesar(self):
        if self.worker:
            self.worker.stop()
            self.worker.wait()
            self.worker = None
            
        self.btn_iniciar.setEnabled(True)
        self.btn_buscar.setEnabled(True)
        self.combo_sensores.setEnabled(True)
        self.btn_iniciar_c.setEnabled(True)
        self.btn_detener.setEnabled(False)
        
        if not self.datos_en_vivo: 
            self.label_b_status.setText("No se capturaron datos.")
            return

        nombre_archivo = f"data/real_time_data/S_LIVE_{int(time.time())}.csv"
        df = pd.DataFrame(self.datos_en_vivo, columns=["tiempo", "ax", "ay", "az", "gx", "gy", "gz"])
        df.to_csv(nombre_archivo, index=False)
        
        self.label_b_status.setText("Guardado")
        self.tabs.setCurrentIndex(0) 
        self.procesar_archivo(nombre_archivo)

if __name__ == "__main__":
    app = QApplication(sys.argv)
    ventana = VentanaPrincipal()
    ventana.show()
    sys.exit(app.exec())