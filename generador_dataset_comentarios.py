import csv
import random

random.seed(42)

PRODUCTOS = [
    "la licuadora",
    "el notebook",
    "los audífonos",
    "la mochila",
    "el mouse",
    "la plancha",
    "el cargador",
    "la silla",
    "el monitor",
    "la cafetera",
    "el teclado",
    "la aspiradora",
    "las zapatillas",
    "la mesa",
    "el parlante",
    "el celular",
    "la tablet",
    "el hervidor",
    "la freidora de aire",
    "el velador",
    "la polera",
    "la chaqueta",
    "el ventilador",
    "la lámpara",
    "el router",
]

POSITIVOS = [
    "funciona excelente y llegó antes de lo esperado",
    "superó mis expectativas, calidad muy buena",
    "100% recomendado, relación precio-calidad increíble",
    "quedé feliz con la compra, todo perfecto",
    "excelente producto, lo volvería a comprar sin dudar",
    "muy buena calidad, se nota que es un producto duradero",
    "llegó en perfecto estado y funciona de maravilla",
    "increíble, mucho mejor de lo que pensé",
    "el mejor producto que he comprado en esta tienda",
    "cumple todo lo que promete, muy satisfecho",
    "estoy encantado con la compra, todo llegó impecable",
    "gran calidad y muy fácil de usar desde el primer día",
    "sin duda vale cada peso, lo recomiendo a ojos cerrados",
    "me sorprendió gratamente, esperaba menos por el precio",
    "atención rápida y producto en perfectas condiciones",
    "un acierto total, justo lo que necesitaba",
    "después de dos semanas de uso sigue funcionando perfecto",
    "la caja venía algo golpeada pero el producto en sí es excelente",
    "tenía dudas antes de comprarlo y resultó mucho mejor de lo que imaginé",
    "no es el más barato pero la calidad lo justifica totalmente",
    "es buenísimo, me gustó mucho y lo recomiendo totalmente",
    "está genial, me llegó rapidísimo y funciona desde el primer momento",
    "me tiene feliz de verdad, cero problemas hasta ahora",
    "quedé muy contento, todo tal cual como lo describían",
    "es una maravilla, por lo que pagué vale totalmente la pena",
    "cumple plenamente con lo ofrecido y agradezco la rápida entrega",
    "presenta excelente terminación, muy conforme con la compra",
    "es un producto de alta calidad y superó claramente mis expectativas",
    "resultó ser una inversión acertada, lo recomiendo plenamente",
    "demoró más de lo previsto en llegar, pero al usarlo valió totalmente la espera",
    "resultó ser excelente, aunque al principio dudé por las malas reseñas",
    "funciona perfecto y estoy muy contento, aunque el embalaje era feo",
    "es un poco caro, pero la calidad se nota y no me arrepiento",
    "terminó encantándome aunque al principio no esperaba mucho",
    "me conquistó, ya compré otro igual para regalar, qué problema más grande",
    "de verdad es increíble, mi familia ya me pidió que no hablara más del tema",
    "llegó antes del plazo y con regalo incluido, atención de diez",
    "sigue como nuevo después de un mes usándolo todos los días",
    "funciona de maravilla y agradezco el despacho tan rápido",
    "es justo lo que buscaba, buen precio y buena terminación",
]

NEGATIVOS = [
    "llegó roto y el servicio al cliente no responde",
    "pésima calidad, dejó de funcionar a los dos días",
    "no lo recomiendo para nada, una pérdida de dinero",
    "muy decepcionado, no es lo que se mostraba en la foto",
    "terrible experiencia, nunca más compro aquí",
    "se rompió al primer uso, calidad muy mala",
    "el envío se demoró un mes y llegó defectuoso",
    "no cumple lo que promete, totalmente decepcionante",
    "producto de mala calidad, no vale lo que cuesta",
    "horrible, no sirve y no hay forma de contactar soporte",
    "una decepción total, no volvería a comprar en este sitio",
    "el material se ve barato y ya se está despegando",
    "pedí uno nuevo y llegó claramente usado",
    "no entiendo las reseñas positivas, a mí me llegó fallando",
    "tuve que devolverlo porque no encendía ni una vez",
    "parecía buena idea pero fue un desastre de principio a fin",
    "la publicidad promete mucho y la realidad es muy distinta",
    "al principio parecía estar bien pero a la semana dejó de servir",
    "esperaba algo mejor considerando el precio que pagué",
    "el soporte técnico nunca resolvió mi problema, muy mala atención",
    "es un desastre, quedó malo a la semana, no lo compren",
    "venía defectuoso y encima no responden los reclamos, una vergüenza",
    "salió pésimo, el dinero peor gastado del año",
    "llegó malo, de ninguna manera vuelvo a comprar acá",
    "es de pésima calidad, se dañó enseguida",
    "presentó fallas desde el primer día de uso, lamento haberlo comprado",
    "salió con fallas, solicité el reembolso y no he recibido respuesta alguna",
    "no corresponde a lo publicado y es de calidad deficiente",
    "llegó con piezas faltantes y el servicio postventa fue insuficiente",
    "se ve lindo y llegó rápido, pero no funciona y nadie me ayuda",
    "venía quebrado por dentro, una lástima porque la caja era preciosa",
    "dejó de andar a los tres días a pesar de que el despacho fue puntual",
    "parecía bueno al comienzo, pero dejó de funcionar y ahora me arrepiento",
    "duró exactamente un día, qué maravilla, felicitaciones a la fábrica",
    "no sirve para nada, excelente idea comprarlo, me encanta perder dinero",
    "llegó roto, genial, justo lo que quería para mi cumpleaños",
    "está súper recomendado si te gusta tirar el dinero a la basura",
    "no sirvió ni para una semana y la garantía no la quieren cubrir",
    "llegó sucio, sin manual y con rayas, estoy muy molesto",
    "fue una pésima experiencia, el vendedor ni siquiera contesta los mensajes",
]

NEUTROS = [
    "cumple su función, nada extraordinario pero tampoco malo",
    "es un producto normal, hace lo que dice la descripción",
    "ni bueno ni malo, está dentro de lo esperado",
    "llegó a tiempo, el producto es correcto para el precio",
    "funciona bien pero no destaca en nada en particular",
    "es aceptable para el uso que le voy a dar",
    "cumple lo básico, no tengo quejas pero tampoco entusiasmo",
    "producto estándar, similar a otros que he comprado antes",
    "está bien, aunque esperaba un poco más por el precio",
    "hace su trabajo, sin sorpresas positivas ni negativas",
    "no es gran cosa pero tampoco es malo, cumple lo justo",
    "es correcto, aunque hay opciones similares en el mercado",
    "ni me encantó ni me decepcionó, es un producto más",
    "funciona como se espera, sin nada que destacar",
    "para el uso ocasional que le doy, es suficiente",
    "el diseño es sencillo y cumple con lo mínimo necesario",
    "no tengo una opinión fuerte, simplemente hace lo que debe",
    "está bien para el precio, tampoco esperaba mucho más",
    "llegó bien empacado, el producto en sí es del montón",
    "cumple, aunque la terminación podría ser un poco mejor",
    "es bastante regular, no destaca ni para bien ni para mal",
    "cumple, no es la gran cosa pero sirve",
    "me deja conforme a medias, funciona pero nada del otro mundo",
    "es normal, hace lo que tiene que hacer y listo",
    "está dentro de lo esperable, ni tan malo ni tan bueno",
    "cumple con las especificaciones indicadas, sin aspectos destacables",
    "es adecuado para un uso moderado y no presenta mayores observaciones",
    "llegó según lo acordado y el desempeño es aceptable",
    "entrega un rendimiento promedio en relación con su precio",
    "llegó tarde pero funciona bien, quedo a mitad de camino entre contento y molesto",
    "está correcto aunque el envío fue lento, no sé si lo volvería a comprar",
    "tiene cosas buenas y cosas malas, termina siendo regular",
    "me gustó en el diseño pero el material podría ser mejor, así que 3 de 5",
    "es increíblemente normal, justo como el resto del mercado",
    "es un producto que simplemente existe, ni lo recomiendo ni lo critico",
    "funciona, aunque aún no sé si valió la pena, necesito más tiempo de uso",
    "sirve para salir del paso y cumple, nada más que agregar",
    "tiene el precio que corresponde, ni caro ni barato",
    "es igual al de la foto, sin sorpresas, aceptable",
    "me basta porque lo uso poco, no tengo mucho que opinar",
]


def generar_comentario(producto, plantillas):
    base = random.choice(plantillas)
    return f"{producto.capitalize()} {base}"


filas = []
for _ in range(400):
    producto = random.choice(PRODUCTOS)
    filas.append((generar_comentario(producto, POSITIVOS), "bueno"))
for _ in range(400):
    producto = random.choice(PRODUCTOS)
    filas.append((generar_comentario(producto, NEGATIVOS), "malo"))
for _ in range(400):
    producto = random.choice(PRODUCTOS)
    filas.append((generar_comentario(producto, NEUTROS), "neutro"))

random.shuffle(filas)

if __name__ == "__main__":
    nombre_archivo = "comentarios_productos.csv"

    with open(
        nombre_archivo, mode="w", newline="", encoding="utf-8"
    ) as archivo_csv:
        writer = csv.writer(archivo_csv)
        writer.writerow(["comentario", "sentimiento"])
        writer.writerows(filas)

    print(f"Total de comentarios guardados en '{nombre_archivo}': {len(filas)}")
    for texto, clase in filas[:9]:
        print(f"[{clase:7s}] {texto}")
