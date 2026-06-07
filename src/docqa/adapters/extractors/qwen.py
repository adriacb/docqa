"""
Extractor de estructura de documento usando Qwen2.5-VL-3B-Instruct.

El modelo se carga/descarga explícitamente mediante load_model/unload_model
para liberar VRAM entre fases del pipeline de ingesta estructurada.
Los imports de torch y transformers son lazy (solo dentro de load_model)
para que el proceso arranque sin GPU disponible.
"""
from __future__ import annotations

import gc
import json
import re
from typing import Any

from loguru import logger

from docqa.kernel.contracts import StructureExtractor

_PROMPT = """Analyze the document layout to identify the structural hierarchy. 

Your task is to extract ONLY the structural headings and output them as a JSON object.



EXTRACTION RULES:

1. EXTRACT HEADINGS (Major titles and sub-headings):

   - Level 1: Major titles, Parts, or Chapters (e.g., 'PART I', 'PREFACE').

   - Level 2: Short sub-headings dividing a section.

   - Level 3: Figure or Table captions.



2. IGNORE BODY TEXT:

   - Do NOT extract narrative paragraphs, full sentences, and BODY TEXT.



3. IGNORE TOC & ARTIFACTS & PAGE INDEX:

   - Do NOT extract Table of Contents or Index lists (e.g., lists mapping chapters to page numbers).

   - Do NOT extract margin artifacts like page numbers, or security stamps (e.g., 'SECURITY RESTRICTED INFORMATION', 'RESTRICTED', '50X1-HUM').



OUTPUT FORMAT:

Return ONLY a valid JSON object matching this schema:

{"sections": [{"level": <integer>, "title": "<string>"}]}



If the page contains no valid headings (e.g., only paragraphs, a TOC, or stamps), you MUST return exactly: {"sections": []}. Do not output markdown formatting in your response.
"""

_CONTEXT_BLOCK = """\
[DOCUMENT_STRUCTURE_SO_FAR]
The document has been processed up to this page. The current active hierarchy is:
  {tpath}
Use this ONLY as context to resolve ambiguous headings. Do NOT re-extract these titles \
unless they physically appear on this image.
[END CONTEXT]

"""
# _PROMPT = """Analyze the document layout to identify the structural hierarchy. 
# Your task is to extract ONLY the structural headings and output them as a JSON object.

# EXTRACTION RULES:
# 1. EXTRACT HEADINGS (Major titles and sub-headings):
#    - Level 1: Major titles, Parts, or Chapters (e.g., 'PART I', 'PREFACE').
#    - Level 2: Short sub-headings dividing a section.
#    - Level 3: Figure or Table captions.

# 2. IGNORE BODY TEXT:
#    - Do NOT extract narrative paragraphs, full sentences, and BODY TEXT.

# 3. IGNORE TOC & ARTIFACTS & PAGE INDEX:
#    - Do NOT extract Table of Contents or Index lists (e.g., lists mapping chapters to page numbers).
#    - Do NOT extract margin artifacts like page numbers, or security stamps (e.g., 'SECURITY RESTRICTED INFORMATION', 'RESTRICTED', '50X1-HUM').

# OUTPUT FORMAT:
# Return ONLY a valid JSON object matching this schema:
# {"sections": [{"level": <integer>, "title": "<string>"}]}

# If the page contains no valid headings (e.g., only paragraphs, a TOC, or stamps), you MUST return exactly: {"sections": []}. Do not output markdown formatting in your response.
# """

class QwenLocalExtractor(StructureExtractor):
    """
    Implementación de StructureExtractor con Qwen2.5-VL-3B-Instruct.

    Devuelve TODOS los títulos de sección detectados en una página,
    en orden de lectura de arriba a abajo.

    Uso típico dentro de StructuredIngestPipeline:
        extractor.load_model()
        try:
            for page_img in pages:
                sections = extractor.extract_sections(page_img)
        finally:
            extractor.unload_model()
    """

    def __init__(
        self,
        model_id: str = "Qwen/Qwen2.5-VL-3B-Instruct",
        device: str = "cuda",
    ) -> None:
        self._model_id = model_id
        self._device = device
        self._model: Any = None
        self._processor: Any = None

    # ------------------------------------------------------------------ #
    # StructureExtractor                                                   #
    # ------------------------------------------------------------------ #

    def load_model(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        logger.info("Cargando {} en {} (bfloat16)…", self._model_id, self._device)
        self._processor = AutoProcessor.from_pretrained(self._model_id)
        self._model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            self._model_id,
            torch_dtype=torch.bfloat16,
            device_map=self._device,
        ).eval()
        logger.info("Qwen VL cargado.")

    def unload_model(self) -> None:
        if self._model is None:
            return
        import torch

        del self._model, self._processor
        self._model = None
        self._processor = None
        gc.collect()
        torch.cuda.empty_cache()
        logger.info("Qwen VL descargado, VRAM liberada.")

    def extract_sections(self, image: Any, current_tpath: list[str] | None = None) -> list[dict]:
        """
        Analiza una imagen de página y devuelve todos los nodos estructurales
        detectados en orden de lectura (arriba → abajo).

        Cada nodo: {"level": int, "title": str}
            level 1 → Parte / Capítulo mayor
            level 2 → Sección / Sub-capítulo
            level 3 → Sub-sección

        Args:
            image: PIL.Image de la página.
            current_tpath: Ruta jerárquica activa hasta esta página.
                Se inyecta en el prompt como contexto para que el modelo
                resuelva títulos ambiguos sin re-extraer secciones anteriores.
                Ej: ["PART I", "CHAPTER 2", "Background"].

        Returns:
            Lista de nodos jerárquicos (puede ser vacía).
        """
        if self._model is None:
            raise RuntimeError("Llama a load_model() antes de extract_sections().")

        import torch
        from qwen_vl_utils import process_vision_info

        if current_tpath:
            tpath_str = " > ".join(current_tpath)
            prompt = _CONTEXT_BLOCK.format(tpath=tpath_str) + _PROMPT
        else:
            prompt = _PROMPT

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt},
                ],
            }
        ]

        text = self._processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self._processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        ).to(self._model.device)

        with torch.no_grad():
            generated_ids = self._model.generate(
                **inputs, 
                max_new_tokens=1024,
                # --- PARÁMETROS DE GENERACIÓN AQUÍ ---
                temperature=0.1,        # 0.0 hace que sea lo más determinista posible
                #do_sample=False,        # APAGADO para tareas de extracción estricta (JSON)
                top_p=0.95,             # Ignorado si do_sample=False, pero buena práctica dejarlo en 1.0
                repetition_penalty=1.0  # 1.0 significa sin penalización
            )

        # Recortar los tokens de entrada del output
        trimmed = [
            out[len(inp):]
            for inp, out in zip(inputs.input_ids, generated_ids)
        ]
        raw = self._processor.batch_decode(
            trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0].strip()

        return self._parse_sections(raw)

    # ------------------------------------------------------------------ #
    # Helpers                                                              #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _parse_sections(raw: str) -> list[dict]:
        """
        Parseo JSON defensivo del esquema jerárquico.

        Estrategia en dos capas:
          1. json.loads sobre el JSON completo (caso nominal).
          2. Si falla (JSON truncado por max_new_tokens), recupera los nodos
             completos con regex sobre el texto crudo.

        Esquema esperado: {"sections": [{"level": int, "title": str}, ...]}
        Filtra nodos con título vacío o level fuera de rango [1, 3].
        """
        def _validate_nodes(nodes: list) -> list[dict]:
            result = []
            for node in nodes:
                if not isinstance(node, dict):
                    continue
                title = str(node.get("title", "")).strip()
                if not title:
                    continue
                try:
                    level = max(1, min(3, int(node.get("level", 1))))
                except (ValueError, TypeError):
                    level = 1
                result.append({"level": level, "title": title})
            return result

        clean = (
            raw.strip()
            .removeprefix("```json")
            .removeprefix("```")
            .removesuffix("```")
            .strip()
        )

        # Capa 1: parseo nominal
        try:
            data = json.loads(clean)
            return _validate_nodes(data.get("sections", []))
        except (json.JSONDecodeError, AttributeError, TypeError):
            pass

        # Capa 2: recuperación de JSON truncado.
        # Extrae todos los objetos {"level": N, "title": "..."} completos que
        # aparezcan en el texto aunque el JSON exterior esté cortado.
        logger.debug("JSON truncado, intentando recuperación parcial para: {!r}", raw[:120])
        recovered = re.findall(
            r'\{\s*"level"\s*:\s*(\d+)\s*,\s*"title"\s*:\s*"((?:[^"\\]|\\.)*)"\s*\}',
            clean,
        )
        if recovered:
            nodes = [{"level": int(lvl), "title": title} for lvl, title in recovered]
            return _validate_nodes(nodes)

        logger.debug("Sin nodos recuperables en: {!r}", raw[:120])
        return []
