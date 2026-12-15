# Voice Detector v0.1

## Estado

`detectors/voice.py` contiene un prototipo heurístico e independiente. No está
conectado a `main.py`, al modo LIVE, a `AudioAnalyzer` como componente de
producción, ni al sistema de LEDs. La interfaz acepta el `AnalysisFrame`
existente, por lo que puede evaluarse aisladamente antes de una futura
integración.

## Interfaz pública

```python
from detectors.voice import VoiceDetector

detector = VoiceDetector()
result = detector.process(frame, dt_seconds=None)

# result.active: estado heurístico de actividad vocal-like
# result.intensity: magnitud suavizada entre 0 y 1
# result.confidence: acuerdo heurístico entre evidencias, entre 0 y 1

detector.reset()
```

`frame` debe ser un `engine.analyzer.AnalysisFrame`. `dt_seconds` es opcional;
si se omite, se usa la duración de bloque de la configuración de audio.
Entradas no finitas, rangos incompatibles y tiempos no positivos se rechazan
con `ValueError`.

## Evidencias y decisión

El detector combina:

- RMS, escalado con una referencia inicial de 0.04 para audio PCM float.
- Proporciones espectrales `low_mid` y `high_mid`; se favorece que haya
  evidencia distribuida en ambas, no solo energía en una frecuencia media.
- `spectral_flatness`, como señal de tonalidad frente a espectro ruidoso.
- `flux_ratio`, como penalización parcial de cambios muy transitorios.
- Un suavizador attack/release y persistencia entre bloques.

El índice de actividad es una combinación heurística acotada de esos factores.
Los valores 0.04 RMS, 25% de energía combinada low-mid/high-mid, el umbral de
actividad 0.25 y el umbral de liberación 0.12 son gates iniciales, no
parámetros entrenados ni calibrados contra anotaciones vocales. La activación
requiere dos bloques consecutivos sobre el umbral; la salida del estado activo
requiere dos bloques consecutivos bajo el umbral de liberación.

`intensity` es la actividad combinada después del suavizado. `confidence` es
un score distinto de acuerdo entre evidencias y persistencia. **No es una
probabilidad**, y ningún valor de estos campos debe interpretarse como una
probabilidad de presencia vocal.

## Limitaciones

`AnalysisFrame` contiene RMS, centroide, flatness, flujo global y proporciones
por bandas; no incluye la forma de onda, pitch, trayectoria melódica,
armonicidad explícita, formantes ni estructura de fonemas. Las proporciones de
bandas tampoco identifican qué instrumento generó la energía. Por tanto:

- El prototipo no puede distinguir de forma fiable una voz cantada de un
  instrumento armónico complejo.
- Un sintetizador o cuerda sostenida con energía parecida puede activar el
  detector; una voz susurrada, muy grave o mezclada en bajo volumen puede no
  hacerlo.
- El tono instrumental puro de la prueba sintética solo comprueba un caso
  sencillo, no representa la variedad de instrumentos musicales.
- Las pruebas sintéticas verifican el cálculo y la estabilidad de la
  heurística, no reconocimiento vocal real ni precisión/recall.
- Los umbrales de RMS dependen del nivel de captura y requerirán calibración
  con sesiones reales anotadas.

Una mejora DSP previa a ML podría analizar el espectro por frames para obtener
pitch, prominencia armónica y envolventes/formantes, además de continuidad de
pitch entre bloques. Una sustitución ML local requeriría datos musicales
etiquetados como voz/instrumento, evaluación reproducible por pistas y un
modelo pequeño validado en el Celeron objetivo. No se descargan ni cargan
modelos en este prototipo.

## Rendimiento

El procesamiento por frame usa operaciones escalares y estado constante; no
realiza FFT ni conserva audio. En la medición local de desarrollo (Python
3.14.10, NumPy 2.5.5, x86_64), el coste mediano de `VoiceDetector.process`
fue **0.0649 ms por frame** en 7 repeticiones de 20 000 llamadas. Esto
representa aproximadamente 0.15% del presupuesto de 42.67 ms por bloque. La
medición no incluye `AudioAnalyzer` y no certifica el rendimiento del equipo
Intel Celeron N5100.

## Integración futura

Antes de conectar el detector al sistema LIVE, se recomienda capturar y
anotar segmentos diversos de voz cantada e instrumentos armónicos, informar
precision/recall y falsos positivos por estilo, y definir qué salida consume
la capa de fusión. Si la separación vocal/instrumental es un requisito real,
las features actuales no son suficientes por sí solas para garantizarla.

El evaluador offline y el esquema de segmentos están descritos en
[tests/annotations/voice/README.md](../tests/annotations/voice/README.md). El
sistema de evaluación trabaja con WAV PCM local y `AnalysisFrame`; no modifica
este detector ni constituye evidencia de reconocimiento vocal hasta que se
ejecuten sesiones con audio real anotado manualmente.
