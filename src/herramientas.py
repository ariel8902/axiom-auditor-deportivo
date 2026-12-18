import io
from pathlib import Path
import re
import unicodedata

import docx
import openpyxl
from pptx import Presentation
from pypdf import PdfReader

DIRECTORIO_BASE = Path(__file__).resolve().parent
CARPETA_NORMATIVIDAD = DIRECTORIO_BASE / "normatividad"


def normalizar_consulta_juridica(texto: str) -> str:
    """Normaliza tildes, espacios y abreviaturas jurídicas comunes."""
    if not texto:
        return ""
    sin_tildes = "".join(
        c for c in unicodedata.normalize("NFD", texto.lower()) if unicodedata.category(c) != "Mn"
    )
    limpio = re.sub(r"\bart\.?\s*(\d+)", r"articulo \1", sin_tildes)
    limpio = re.sub(r"\barts\.?\s*(\d+)", r"articulo \1", limpio)
    return " ".join(limpio.strip().split())


def _extraer_texto_pdf_bytes(data: bytes) -> str:
    lector = PdfReader(io.BytesIO(data))
    paginas = []
    for idx, pagina in enumerate(lector.pages, start=1):
        txt = (pagina.extract_text() or "").strip()
        if txt:
            paginas.append(f"--- Página {idx} ---\n{txt}")
    return "\n\n".join(paginas)


def _extraer_texto_docx_bytes(data: bytes) -> str:
    doc = docx.Document(io.BytesIO(data))
    partes = []
    for p in doc.paragraphs:
        if p.text.strip():
            partes.append(p.text.strip())
    for tabla in doc.tables:
        for fila in tabla.rows:
            celdas = [c.text.strip().replace("\n", " ") for c in fila.cells]
            if any(celdas):
                partes.append(" | ".join(celdas))
    return "\n".join(partes)


def _extraer_texto_excel_bytes(data: bytes) -> str:
    wb = openpyxl.load_workbook(io.BytesIO(data), data_only=True)
    hojas_txt = []
    for nombre_hoja in wb.sheetnames:
        hoja = wb[nombre_hoja]
        filas_txt = [f"=== Hoja: {nombre_hoja} ==="]
        for fila in hoja.iter_rows(values_only=True):
            valores = [str(v).strip() if v is not None else "" for v in fila]
            if any(valores):
                filas_txt.append(" | ".join(valores))
        if len(filas_txt) > 1:
            hojas_txt.append("\n".join(filas_txt))
    return "\n\n".join(hojas_txt)


def _extraer_texto_pptx_bytes(data: bytes) -> str:
    prs = Presentation(io.BytesIO(data))
    diapositivas = []
    for idx, slide in enumerate(prs.slides, start=1):
        textos_slide = []
        for shape in slide.shapes:
            if shape.has_text_frame:
                for p in shape.text_frame.paragraphs:
                    linea = p.text.strip()
                    if linea:
                        textos_slide.append(linea)
            if shape.has_table:
                for row in shape.table.rows:
                    celdas = [cell.text.strip().replace("\n", " ") for cell in row.cells]
                    if any(celdas):
                        textos_slide.append(" | ".join(celdas))
        if textos_slide:
            diapositivas.append(f"--- Diapositiva {idx} ---\n" + "\n".join(textos_slide))
    return "\n\n".join(diapositivas)


def extraer_texto_archivo(archivo) -> str:
    """Extrae texto completo de archivos subidos en Streamlit (PDF, DOCX, XLSX, XLS, PPTX, TXT)."""
    if archivo is None:
        return ""

    nombre = getattr(archivo, "name", "documento.txt").lower()
    if hasattr(archivo, "getvalue"):
        data = archivo.getvalue()
    elif hasattr(archivo, "read"):
        data = archivo.read()
    else:
        return ""

    if not data:
        return ""

    try:
        if nombre.endswith(".pdf"):
            return _extraer_texto_pdf_bytes(data)
        if nombre.endswith(".docx"):
            return _extraer_texto_docx_bytes(data)
        if nombre.endswith((".xlsx", ".xls")):
            return _extraer_texto_excel_bytes(data)
        if nombre.endswith(".pptx"):
            return _extraer_texto_pptx_bytes(data)
        return data.decode("utf-8", errors="replace").strip()
    except Exception as e:
        return f"[Error al leer el archivo '{nombre}': {e}]"


# Alias de compatibilidad por si algún módulo previo usa otro nombre
leer_archivo_subido = extraer_texto_archivo
procesar_documento_subido = extraer_texto_archivo


def _cargar_texto_norma_local(ruta_archivo: Path) -> str:
    ext = ruta_archivo.suffix.lower()
    data = ruta_archivo.read_bytes()
    if ext == ".pdf":
        return _extraer_texto_pdf_bytes(data)
    if ext == ".docx":
        return _extraer_texto_docx_bytes(data)
    if ext == ".txt":
        return data.decode("utf-8", errors="replace")
    return ""


def consultar_articulos_ley_local(consulta: str) -> str:
    """Busca artículos o temas exactos dentro de los archivos normativos en D:\\Proyectos\\Aleia\\normatividad."""
    if not CARPETA_NORMATIVIDAD.exists():
        return ""

    consulta_norm = normalizar_consulta_juridica(consulta)
    numeros_articulo = re.findall(r"\barticulo\s+(\d+[a-z]?)\b", consulta_norm)
    numeros_norma = re.findall(r"\b(?:ley|decreto|resolucion)\s+(\d+)\b", consulta_norm)

    archivos = [
        f
        for f in CARPETA_NORMATIVIDAD.iterdir()
        if f.is_file() and f.suffix.lower() in {".pdf", ".docx", ".txt"}
    ]
    if not archivos:
        return ""

    if numeros_norma:
        filtrados = [
            f
            for f in archivos
            if any(num in normalizar_consulta_juridica(f.stem) for num in numeros_norma)
        ]
        if filtrados:
            archivos = filtrados

    resultados = []
    for archivo in archivos:
        try:
            texto_completo = _cargar_texto_norma_local(archivo)
        except Exception:
            continue

        if not texto_completo.strip():
            continue

        texto_norm = normalizar_consulta_juridica(texto_completo)
        fragmentos_encontrados = []

        if numeros_articulo:
            for num_art in numeros_articulo:
                patron = re.compile(
                    rf"(art[íi]culo\s+{re.escape(num_art)}\b[\s\S]{{0,2400}}?)(?=\n\s*art[íi]culo\s+\d+|\Z)",
                    re.IGNORECASE,
                )
                for match in patron.finditer(texto_completo):
                    bloque = match.group(1).strip()
                    if bloque and bloque not in fragmentos_encontrados:
                        fragmentos_encontrados.append(bloque)
        else:
            palabras_clave = [
                p
                for p in consulta_norm.split()
                if len(p) > 4 and p not in {"sobre", "segun", "donde", "cual", "articulo", "norma", "colombia"}
            ]
            if palabras_clave:
                lineas = texto_completo.splitlines()
                for i, linea in enumerate(lineas):
                    linea_n = normalizar_consulta_juridica(linea)
                    if any(pk in linea_n for pk in palabras_clave):
                        inicio = max(0, i - 2)
                        fin = min(len(lineas), i + 12)
                        bloque = "\n".join(lineas[inicio:fin]).strip()
                        if bloque and bloque not in fragmentos_encontrados:
                            fragmentos_encontrados.append(bloque)
                        if len(fragmentos_encontrados) >= 4:
                            break

        if fragmentos_encontrados:
            encabezado = f"=== NORMATIVIDAD LOCAL VERIFICADA ({archivo.name}) ==="
            cuerpo = "\n\n---\n\n".join(fragmentos_encontrados[:5])
            resultados.append(f"{encabezado}\n{cuerpo}")

    return "\n\n".join(resultados)