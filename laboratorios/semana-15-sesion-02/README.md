# Semana 15, Sesión 2: Laboratorio Integrador II

> Objetivo: aplicar de forma integrada los temas de modelado, despliegue, monitoreo y comunicación del curso.

**Sin lectura nueva.**

## El caso

Dos hoteles en Portugal, uno de ciudad y uno de playa. Cada lunes, el área de ingresos decide qué habitaciones de las llegadas de esa semana vuelve a vender, apostando a que esas reservas se van a cancelar. Las dos formas de equivocarse no cuestan lo mismo:

| Error | Qué pasa | Costo |
|---|---|---|
| Se sobrevende y el huésped llega | Hay que alojarlo en otro hotel | 200 euros |
| No se sobrevende y la reserva se cancela | La habitación queda vacía | 100 euros |

Tu trabajo: un modelo que estime la probabilidad de cancelación de cada reserva, puesto a correr cada lunes, vigilado mes a mes y explicado al stakeholder del negocio.

## Los datos

[`starter/reservas_hotel.parquet`](./starter/reservas_hotel.parquet): 119 208 reservas con llegada entre el 1 de julio de 2015 y el 31 de agosto de 2017, de [Hotel booking demand](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand) (Kaggle). Las publicaron Nuno Antonio, Ana de Almeida y Luís Nunes en [*Data in Brief*, 22 (2019), 41-49](https://doi.org/10.1016/j.dib.2018.11.126), con licencia CC BY 4.0. La descripción de cada columna está en la página de Kaggle; el objetivo es `is_canceled`.

El archivo ya está limpio: la fecha de llegada viene armada en `arrival_date`, el texto `"NULL"` de `country`, `agent` y `company` es un nulo, y se quitaron 180 reservas sin huéspedes y 2 con una tarifa imposible. Las filas idénticas se conservan: el dataset no trae identificador (`id_reserva` es el número de fila del original), y los autores dicen que cada fila es una reserva.

## Cómo se trabaja

Todo corre desde la carpeta `starter/`, con MLflow en el puerto 5050:

```
cd laboratorios/semana-15-sesion-02/starter
```

Son seis etapas. En cada una completas los `TODO` del archivo que dice la tabla, corres el script y después `python comprobar.py`. Pasas a la siguiente etapa cuando la tuya dice `OK`: cada script lee lo que dejó el anterior. Los scripts corren sin resolver; la salida de la primera corrida es parte del laboratorio.

| Etapa | Integra | Archivos | `TODO` |
|---|---|---|---|
| 1. El warehouse | Semanas 5 y 11 | `cargar.py` | 1 y 2 |
| 2. Entrenar y elegir | Semanas 9 a 11 | `entrenar.py`, `hotel.py` | 3 a 5 |
| 3. Registrar | Semanas 11 y 13 | `registrar.py` | 6 y 7 |
| 4. Puntuar la semana | Semana 12 | `puntuar_semana.py`, `test_puntuar_semana.py` | 8 a 10 |
| 5. Monitorear y decidir | Semanas 13 a 15 | `monitorear.py` | 11, y dos pasos sin `TODO` |
| 6. Comunicar | Semana 14 | este README | |

`hotel.py` es lo que comparten todas las etapas: las columnas del modelo, la preparación, los costos y `leer(periodo)`, que trae un período desde DuckDB.

## Etapa 1: el warehouse

`cargar.py` crea `hotel.duckdb` con la tabla `reservas` y la vista `reservas_modelo`, que agrega el período de cada reserva: entrenamiento hasta 2016, validación de enero a abril de 2017 y producción de mayo a agosto de 2017. El período de producción hace de "el futuro": el modelo no lo ve hasta la Etapa 5.

```
python cargar.py
```

- [x] Corrí `cargar.py` sin resolver y leí el período provisional.
- [x] TODO 1: el período sale de `arrival_date`.
- [x] TODO 2: el resumen por período muestra reservas, tasa de cancelación y fechas.
- [x] `comprobar.py` dice `Etapa 1: OK`.

**Respuesta 1 (TODO 1 y 2):** con el período provisional, ¿desde qué fecha empezaba la validación? Si el modelo se usa por primera vez en enero de 2017, ¿qué sabría al entrenar que ese día todavía no existe?

Con el período provisional, la validación no empezaba en una fecha: era un 20% al azar (`id_reserva % 5 = 0`) de todas las reservas desde el 1 de julio de 2015, y el entrenamiento llegaba hasta el 30 de abril de 2017. Si el modelo se usa por primera vez en enero de 2017, al entrenar sabría cómo se comportaron las reservas de enero a abril de 2017 (cuántas cancelaron, a qué precio, con qué anticipación), que ese día todavía no existen: el error de validación saldría optimista.

## Etapa 2: entrenar y elegir

`entrenar.py` entrena una regresión logística (la línea base) y un bosque aleatorio, elige el umbral de cada uno por costo en validación y deja las dos corridas en el experimento `cancelaciones-hotel` de MLflow.

```
python entrenar.py
```

- [x] TODO 3: `mejor_umbral` devuelve el umbral de menor costo.
- [x] TODO 4: cada corrida guarda sus métricas y el pipeline como artefacto `modelo`.
- [x] Corrí `entrenar.py` y leí el costo de los dos modelos.
- [x] TODO 5 (`hotel.py`): quité la columna que no se conoce al puntuar, y volví a correr `entrenar.py`.
- [x] `comprobar.py` dice `Etapa 2: OK`.

**Respuesta 2 (antes del TODO 5):** costo 0 y recall 1.0 en los dos modelos. ¿Qué columna lo explica? ¿Qué día se conoce su valor?

`reservation_status`: dice si la reserva terminó en `Canceled`, `No-Show` o `Check-Out`, es decir, el resultado mismo. Su valor se conoce cuando la reserva se cancela o cuando el huésped llega o se va, siempre después de la decisión del lunes.

**Respuesta 3 (después del TODO 5):** ¿qué modelo gana, con qué umbral y qué costo? ¿Cuánto ahorra, en euros y en porcentaje, frente a no sobrevender nunca?

Gana el bosque aleatorio, con umbral 0.5 y un costo de 421 900 euros en validación (la línea base: 444 200 con umbral 0.55). Frente a no sobrevender nunca (673 600 euros), ahorra 251 700 euros, un 37.4%.

## Etapa 3: registrar

`registrar.py` toma la corrida más barata de la última ejecución de `entrenar.py`, la registra como una versión nueva de `cancelaciones-hotel` con su umbral como etiqueta y le pone el alias `produccion`.

```
python registrar.py
```

- [x] TODO 6: las corridas quedan ordenadas por `metrics.costo_validacion`.
- [x] TODO 7: la versión nueva tiene el alias `produccion`.
- [ ] Vi la versión, su etiqueta `umbral` y su corrida en la pestaña **Models** de MLflow.
- [x] `comprobar.py` dice `Etapa 3: OK`.

**Respuesta 4:** en MLflow, el experimento tiene también las corridas con costo 0. ¿Por qué `registrar.py` no eligió una de ellas? Si alguien pregunta dentro de un mes con qué columnas se entrenó el modelo de `produccion`, ¿dónde lo ves?

Porque `registrar.py` solo elige entre las corridas de la última ejecución de `entrenar.py` (el mayor `params.ejecucion`), y las de costo 0 son de la ejecución anterior, la que todavía usaba `reservation_status`. Las columnas están en el parámetro `columnas` de la corrida de la versión: la versión de `produccion` guarda su `run_id`, y la corrida, sus parámetros, en MLflow.

## Etapa 4: puntuar la semana

`puntuar_semana.py` carga la versión `produccion` y su umbral desde el registro, trae de DuckDB las llegadas de la semana y escribe `semana_<lunes>.csv`, con la versión que puntuó cada reserva.

```
python puntuar_semana.py 2017-08-07
pytest -v
```

- [x] TODO 8: la consulta trae las llegadas del lunes al domingo.
- [x] TODO 9: `puntuar` devuelve las cinco columnas del docstring.
- [x] TODO 10: `test_sobrevender_sigue_al_umbral` tiene sus `assert`, y `pytest -v` pasa.
- [x] `comprobar.py` dice `Etapa 4: OK`.

**Respuesta 5:** ¿cuántas llegadas tiene la semana del 7 de agosto y cuántas se sobrevenden? Esta decisión se toma en lote, el lunes. ¿Qué tendría que pasar en el hotel para que hiciera falta puntuar cada reserva en línea, al momento de hacerla?

La semana del 7 de agosto tiene 1089 llegadas, y el modelo marca 236 para sobrevender (22%). Haría falta puntuar en línea si la decisión se tomara al momento de reservar: por ejemplo, pedir un depósito o cambiar el precio a las reservas con alta probabilidad de cancelar, o si muchas reservas se hicieran después del lunes para llegar esa misma semana, cuando el lote ya corrió.

**Respuesta 6 (TODO 10):** antes de escribir los `assert`, ¿qué decía `pytest` de `test_sobrevender_sigue_al_umbral`? ¿Por qué eso no prueba nada?

Decía que pasaba (`PASSED`), incluso cuando `puntuar` todavía devolvía `sobrevender` en `False` para todas. No prueba nada porque una prueba sin `assert` solo comprueba que el código no lanza un error: nunca puede fallar, diga lo que diga la salida.

## Etapa 5: monitorear y decidir

`monitorear.py` puntúa las reservas de mayo a agosto de 2017 con la versión `produccion` y arma, mes por mes, el recall, el costo con y sin modelo, el PSI de `lead_time` contra el entrenamiento y una decisión. Después, la tasa de reubicación de los huéspedes de Portugal y del resto. El criterio está en las constantes del principio del archivo.

```
python monitorear.py
```

- [x] TODO 11: `psi`, la misma función de la Semana 14, Sesión 1.
- [x] `con_decision`, sin `TODO`: sigue el docstring.
- [x] `reubicados_por_grupo`, sin `TODO`: sigue el docstring.
- [x] `comprobar.py` dice `Etapa 5: OK`.

**Respuesta 7:** ¿qué meses dicen `ajustar`, y por cuál de las dos condiciones cada uno? ¿Algún mes dice `retirar`? ¿Qué significa eso en euros?

Julio y agosto dicen `ajustar`. Julio, por las dos condiciones: PSI de `lead_time` de 0.308 (más que 0.25) y recall de 0.473 (menos que 0.85 × 0.5806 = 0.494). Agosto, solo por el recall (0.436; su PSI es 0.227). Ningún mes dice `retirar`: el modelo siempre costó menos que no usarlo. En los cuatro meses costó 625 700 euros contra 899 800 sin modelo, un ahorro de 274 100, pero el ahorro se achica: 116 900 euros en mayo (42%), 30 600 en julio (15%) y 34 200 en agosto (19%).

**Respuesta 8:** el PSI compara cada mes contra todo el entrenamiento, que incluye eneros y febreros. ¿El PSI de julio mide deriva, o mide el verano? ¿Contra qué referencia compararías julio de 2017?

Mide sobre todo el verano: en verano se reserva con más anticipación (la mediana de `lead_time` en julio de 2016 fue 118 días, contra 65 en todo el entrenamiento), así que julio se ve lejos de una referencia que mezcla todo el año aunque nada haya cambiado. Compararía julio de 2017 con julio de 2016: contra esa referencia, el PSI baja de 0.308 a 0.096, por debajo del umbral.

**Respuesta 9:** ¿qué meses salen para revisar? De cada 100 huéspedes de Portugal que llegaron en julio, ¿a cuántos se reubicó? ¿Y del resto? `country` es una columna del modelo: ¿la dejarías? ¿Qué necesitas saber para decidirlo, y quién decide?

Julio y agosto. De cada 100 huéspedes de Portugal que llegaron en julio, se reubicó a unos 13 (12.6%); del resto, a unos 9 (8.8%). En agosto, 9.6 contra 6.5. No dejaría `country` sin revisarlo: antes necesito saber si la diferencia viene del país o de algo que se le parece (segmento, canal, grupos, tipo de depósito), cuánto sube el costo si la quito, y si usar la nacionalidad es aceptable legalmente. Lo decide la gerencia de ingresos con legal o cumplimiento, no el equipo de datos solo, porque el costo lo pagan los huéspedes portugueses reubicados.

## Etapa 6: comunicar

Con los números de `monitoreo.csv` y `reubicados.csv`, escribe lo que le dirías el 1 de septiembre de 2017 a la gerencia del hotel, que decide si el modelo sigue.

**El título (la conclusión, en una oración):**

El modelo ahorró 274 100 euros de mayo a agosto, pero desde julio ahorra la cuarta parte que en mayo y reubica a los huéspedes portugueses una vez y media más que al resto: hay que actualizarlo.

**El número que la sostiene, en euros, con su supuesto:**

274 100 euros ahorrados en cuatro meses: con el modelo, los errores costaron 625 700 euros; sin sobrevender nada, 899 800. Supone que reubicar a un huésped cuesta 200 euros y que una habitación vacía cuesta 100. En julio y agosto el ahorro bajó a unos 31 000 y 34 000 euros por mes, contra 116 900 en mayo.

**La limitación que tienen que conocer:**

Esos costos son supuestos, no la contabilidad del hotel; el modelo aprendió con reservas hasta 2016 y detecta cada vez menos cancelaciones (de 59 a 44 de cada 100); y un mes se puede juzgar recién cuando termina. Además, en julio y agosto reubicó a 10 a 13 de cada 100 huéspedes de Portugal que llegaron, contra 6 a 9 del resto.

**El pedido (qué decisión necesitas de ellos):**

Que aprueben reentrenar el modelo con las reservas hasta agosto de 2017 y que decidan, con legal, si el modelo puede usar el país del huésped. Mientras tanto, recomendamos seguir usándolo: aun en su peor mes ahorró unos 30 000 euros.

## Checklist final

- [x] `python comprobar.py` dice `OK` en las cinco etapas.
- [x] `pytest -v` pasa.
- [x] Las nueve respuestas y la Etapa 6 están escritas, con sus números.
- [x] Hiciste commit y push de `starter/` y de este README a tu fork (`hotel.duckdb` y el registro de MLflow no se suben).

**Si terminas antes:** agrega `assigned_room_type` a `CATEGORICAS`, vuelve a correr `entrenar.py` y compara el costo. ¿Cuándo se conoce el tipo de habitación asignada? ¿La usarías para puntuar la semana?

Con `assigned_room_type`, el bosque cuesta 419 200 euros en validación (umbral 0.45), solo 2700 menos. El tipo de habitación asignada se conoce recién en el check-in, cuando el huésped llega: entre las reservas canceladas, solo un 2.5% tiene una habitación asignada distinta de la reservada, contra un 16.9% de las que llegaron. Es otra filtración, más chica que `reservation_status`, y no la usaría para puntuar la semana.
