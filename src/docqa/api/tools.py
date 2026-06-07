import asyncio
from typing import Annotated

from fastapi import Request
from pydantic import Field

from docqa.api.deps import get_search
from docqa.api.schemas import SearchResultSchema
from docqa.pipeline.search import SearchPipeline


def rag_search_tool(
    request: Request,
) -> callable:
    """
    Factory function que devuelve la herramienta (Tool) vinculada
    al request actual (para resolver el pipeline del estado de FastAPI).
    """
    
    async def search_corpus(
        query: Annotated[str, Field(description="La pregunta detallada para buscar en el corpus de documentos.")],
        top_k: Annotated[int, Field(default=3, description="Número de páginas o secciones a recuperar.")],
    ) -> str:
        """
        Busca información semántica en el repositorio de documentos y manuales indexados.
        Devuelve un JSON stringificado con los resultados más relevantes encontrados.
        """
        pipeline: SearchPipeline = get_search(request)
        results = await pipeline.execute(query, top_k)
        
        if not results:
            return "No se encontraron resultados relevantes."
            
        formatted = [
            SearchResultSchema(
                doc_id=r.doc_id,
                filename=r.filename,
                page_num=r.page_num,
                score=r.score,
                metadata=r.metadata,
            ).model_dump(mode="json")
            for r in results
        ]
        
        import json
        return json.dumps(formatted, ensure_ascii=False, indent=2)

    return search_corpus
