"""
Sistema RAG (Retrieval-Augmented Generation) Completo
======================================================

Implementación completa de un sistema RAG con Python y Ollama.
Incluye: chunking, embeddings, vector store, retrieval, generación y evaluación.

Requisitos:
-----------
pip install langchain langchain-community chromadb sentence-transformers ollama numpy

Antes de ejecutar:
------------------
1. Instalar Ollama: https://ollama.ai
2. Descargar modelo: ollama pull llama3.2
3. Ejecutar: python rag_system_complete.py

Autor: Sistema RAG Avanzado
Fecha: Octubre 2025
"""

import ollama
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
import numpy as np
from typing import List, Dict, Optional
import warnings
warnings.filterwarnings('ignore')


# =============================================================================
# MÓDULO 1: PROCESAMIENTO DE DOCUMENTOS
# =============================================================================

class DocumentProcessor:
    """Procesador de documentos para sistemas RAG"""
    
    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50):
        """
        Inicializa el procesador de documentos.
        
        Args:
            chunk_size: Tamaño máximo de cada fragmento en caracteres
            chunk_overlap: Número de caracteres solapados entre fragmentos
        """
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
        print(f"✓ DocumentProcessor inicializado (chunk_size={chunk_size}, overlap={chunk_overlap})")
    
    def process_documents(self, documents: List[str]) -> List[str]:
        """
        Segmenta documentos en fragmentos manejables.
        
        Args:
            documents: Lista de documentos en texto plano
            
        Returns:
            Lista de chunks procesados
        """
        chunks = []
        for doc in documents:
            doc_chunks = self.text_splitter.split_text(doc)
            chunks.extend(doc_chunks)
        
        print(f"✓ Procesados {len(documents)} documentos → {len(chunks)} chunks")
        return chunks


# =============================================================================
# MÓDULO 2: VECTOR STORE
# =============================================================================

class RAGVectorStore:
    """Gestión del almacén vectorial para RAG"""
    
    def __init__(self, collection_name: str = "rag_collection"):
        """
        Inicializa el vector store.
        
        Args:
            collection_name: Nombre de la colección en ChromaDB
        """
        print("⚙️  Inicializando modelo de embeddings...")
        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_kwargs={'device': 'cpu'}
        )
        self.collection_name = collection_name
        self.vectorstore = None
        print(f"✓ RAGVectorStore inicializado (collection={collection_name})")
    
    def create_vectorstore(self, chunks: List[str]):
        """
        Crea el vector store indexando los chunks.
        
        Args:
            chunks: Lista de fragmentos de texto a indexar
        """
        print("⚙️  Creando vector store (esto puede tardar unos segundos)...")
        self.vectorstore = Chroma.from_texts(
            texts=chunks,
            embedding=self.embeddings,
            collection_name=self.collection_name
        )
        print(f"✓ Vector store creado con {len(chunks)} chunks indexados")
    
    def similarity_search(self, query: str, k: int = 3) -> List[Dict]:
        """
        Busca los k documentos más similares a la consulta.
        
        Args:
            query: Consulta del usuario
            k: Número de documentos a recuperar
            
        Returns:
            Lista de documentos con sus scores de similitud
        """
        if not self.vectorstore:
            raise ValueError("Vector store no inicializado. Ejecuta create_vectorstore() primero.")
        
        results = self.vectorstore.similarity_search_with_score(query, k=k)
        
        return [
            {
                "content": doc.page_content,
                "similarity_score": float(score)
            }
            for doc, score in results
        ]


# =============================================================================
# MÓDULO 3: SISTEMA RAG PRINCIPAL
# =============================================================================

class RAGSystem:
    """Sistema RAG completo con Ollama y ChromaDB"""
    
    def __init__(self, 
                 model_name: str = "llama3.2",
                 vector_store: Optional[RAGVectorStore] = None):
        """
        Inicializa el sistema RAG.
        
        Args:
            model_name: Nombre del modelo Ollama a utilizar
            vector_store: Instancia del vector store
        """
        self.model_name = model_name
        self.vector_store = vector_store
        
        # Verificar que Ollama esté disponible
        try:
            ollama.list()
            print(f"✓ Ollama conectado correctamente")
            print(f"✓ Modelo configurado: {model_name}")
        except Exception as e:
            print(f"✗ Error conectando con Ollama: {e}")
            print("  Asegúrate de que Ollama está instalado y ejecutándose")
            raise
    
    def _construct_prompt(self, query: str, context_docs: List[Dict]) -> str:
        """
        Construye el prompt augmentado con contexto recuperado.
        
        Args:
            query: Pregunta del usuario
            context_docs: Documentos recuperados
            
        Returns:
            Prompt completo para el LLM
        """
        context = "\n\n".join([
            f"[Documento {i+1}]\n{doc['content']}" 
            for i, doc in enumerate(context_docs)
        ])
        
        prompt = f"""Eres un asistente experto en arquitectura de software. 

Utiliza ÚNICAMENTE la información proporcionada en los siguientes documentos para responder la pregunta. Si la información no está en los documentos, indica claramente que no puedes responder con la información disponible.

CONTEXTO:
{context}

PREGUNTA: {query}

INSTRUCCIONES:
- Base tu respuesta exclusivamente en el contexto proporcionado
- Si mencionas conceptos, explícalos usando la información del contexto
- Si el contexto no contiene información suficiente, sé honesto al respecto
- Proporciona una respuesta clara, estructurada y precisa

RESPUESTA:"""
        
        return prompt
    
    def query(self, 
              question: str, 
              k_documents: int = 3,
              temperature: float = 0.3,
              verbose: bool = False) -> Dict:
        """
        Procesa una consulta a través del pipeline RAG completo.
        
        Args:
            question: Pregunta del usuario
            k_documents: Número de documentos a recuperar
            temperature: Controla aleatoriedad (0=determinista, 1=creativo)
            verbose: Si True, muestra información detallada
            
        Returns:
            Diccionario con respuesta y metadata
        """
        if not self.vector_store:
            raise ValueError("Vector store no configurado")
        
        # PASO 1: Recuperación de documentos relevantes
        if verbose:
            print("\n" + "="*70)
            print("PASO 1: RECUPERACIÓN DE DOCUMENTOS")
            print("="*70)
        
        retrieved_docs = self.vector_store.similarity_search(
            question, 
            k=k_documents
        )
        
        if verbose:
            for i, doc in enumerate(retrieved_docs, 1):
                print(f"\n[Documento {i}] - Similitud: {doc['similarity_score']:.4f}")
                print(f"{doc['content'][:200]}...")
        
        # PASO 2: Construcción del prompt augmentado
        if verbose:
            print("\n" + "="*70)
            print("PASO 2: CONSTRUCCIÓN DEL PROMPT")
            print("="*70)
        
        prompt = self._construct_prompt(question, retrieved_docs)
        
        if verbose:
            print("✓ Prompt augmentado construido con contexto\n")
            print("🔍 PROMPT COMPLETO ENVIADO AL LLM:")
            print("-" * 70)
            print(prompt)
            print("-" * 70)
            print(f"\n📏 Longitud del prompt: {len(prompt)} caracteres")
            print(f"📊 Número de documentos en contexto: {len(retrieved_docs)}")
        
        # PASO 3: Generación con el LLM
        if verbose:
            print("\n" + "="*70)
            print("PASO 3: GENERACIÓN DE RESPUESTA")
            print("="*70)
            print("⚙️  Generando respuesta con LLM...")
            print(f"   - Modelo: {self.model_name}")
            print(f"   - Temperature: {temperature}")
            print(f"   - Top-p: 0.9")
            print(f"   - Top-k: 40")
        
        response = ollama.generate(
            model=self.model_name,
            prompt=prompt,
            options={
                "temperature": temperature,
                "top_p": 0.9,
                "top_k": 40
            }
        )
        
        if verbose:
            print("✓ Respuesta generada")
        
        return {
            "answer": response['response'],
            "retrieved_docs": retrieved_docs,
            "prompt": prompt,  # Incluimos el prompt en la respuesta
            "tokens_generated": response.get('eval_count', 0),
            "generation_time": response.get('eval_duration', 0) / 1e9
        }
    
    def interactive_session(self):
        """Sesión interactiva de preguntas y respuestas"""
        print("\n" + "="*70)
        print("🤖 SISTEMA RAG INTERACTIVO")
        print("="*70)
        print("Escribe 'salir' para terminar")
        print("Escribe 'ayuda' para ver comandos disponibles\n")
        
        while True:
            question = input("❓ Tu pregunta: ").strip()
            
            if question.lower() in ['salir', 'exit', 'quit']:
                print("\n¡Hasta luego! 👋")
                break
            
            if question.lower() == 'ayuda':
                print("\nComandos disponibles:")
                print("  - salir: Terminar sesión")
                print("  - ayuda: Mostrar esta ayuda")
                print("  - Cualquier otra cosa: Hacer una pregunta\n")
                continue
            
            if not question:
                continue
            
            print("\n⚙️  Procesando...\n")
            
            try:
                result = self.query(question, verbose=True)
                
                print("\n💡 RESPUESTA:")
                print("-" * 70)
                print(result['answer'])
                print("-" * 70)
                print(f"📊 Documentos consultados: {len(result['retrieved_docs'])}")
                print(f"⏱️  Tiempo de generación: {result['generation_time']:.2f}s\n")
            except Exception as e:
                print(f"✗ Error procesando consulta: {e}\n")


# =============================================================================
# MÓDULO 4: EVALUACIÓN DE CALIDAD
# =============================================================================

class RAGEvaluator:
    """Evaluador de calidad para sistemas RAG"""
    
    def __init__(self, llm_model: str = "llama3.2"):
        """
        Inicializa el evaluador.
        
        Args:
            llm_model: Modelo a usar para evaluación
        """
        self.model = llm_model
        print(f"✓ RAGEvaluator inicializado (modelo={llm_model})")
    
    def evaluate_faithfulness(self, answer: str, context: str) -> float:
        """
        Evalúa si la respuesta está fundamentada en el contexto.
        
        Args:
            answer: Respuesta generada
            context: Contexto proporcionado
            
        Returns:
            Score de 0 a 1
        """
        prompt = f"""Evalúa si la siguiente RESPUESTA está completamente fundamentada en el CONTEXTO proporcionado.

CONTEXTO:
{context}

RESPUESTA:
{answer}

¿La respuesta está completamente soportada por el contexto sin añadir información externa? 
Responde únicamente con un número del 0 al 10.

Puntuación:"""
        
        try:
            response = ollama.generate(
                model=self.model,
                prompt=prompt,
                options={"temperature": 0.0}
            )
            score = float(response['response'].strip().split()[0])
            return min(max(score, 0), 10) / 10
        except:
            return 0.5
    
    def evaluate_answer_relevancy(self, question: str, answer: str) -> float:
        """
        Evalúa qué tan bien responde el sistema a la pregunta.
        
        Args:
            question: Pregunta original
            answer: Respuesta generada
            
        Returns:
            Score de 0 a 1
        """
        prompt = f"""Evalúa qué tan bien la siguiente RESPUESTA contesta la PREGUNTA.

PREGUNTA:
{question}

RESPUESTA:
{answer}

¿La respuesta es relevante y aborda adecuadamente la pregunta?
Responde únicamente con un número del 0 al 10.

Puntuación:"""
        
        try:
            response = ollama.generate(
                model=self.model,
                prompt=prompt,
                options={"temperature": 0.0}
            )
            score = float(response['response'].strip().split()[0])
            return min(max(score, 0), 10) / 10
        except:
            return 0.5
    
    def comprehensive_evaluation(self, 
                                 question: str, 
                                 answer: str, 
                                 context: str) -> Dict:
        """
        Evaluación completa de una respuesta RAG.
        
        Args:
            question: Pregunta original
            answer: Respuesta generada
            context: Contexto usado
            
        Returns:
            Diccionario con métricas de evaluación
        """
        print("\n⚙️  Evaluando calidad de la respuesta...")
        
        faithfulness = self.evaluate_faithfulness(answer, context)
        answer_relevancy = self.evaluate_answer_relevancy(question, answer)
        
        # Score compuesto
        scores = [faithfulness, answer_relevancy]
        harmonic_mean = len(scores) / sum(1/s if s > 0 else float('inf') for s in scores)
        
        # Interpretación
        if faithfulness < 0.5:
            interpretation = "⚠️  Posibles alucinaciones detectadas"
        elif answer_relevancy < 0.5:
            interpretation = "⚠️  Respuesta no aborda adecuadamente la pregunta"
        elif all(s > 0.8 for s in scores):
            interpretation = "✅ Respuesta de alta calidad"
        else:
            interpretation = "✓ Respuesta aceptable con margen de mejora"
        
        return {
            "faithfulness": faithfulness,
            "answer_relevancy": answer_relevancy,
            "composite_score": harmonic_mean,
            "interpretation": interpretation
        }


# =============================================================================
# DATOS DE EJEMPLO
# =============================================================================

EXAMPLE_DOCUMENTS = [
    """La arquitectura hexagonal, también conocida como arquitectura de puertos y 
    adaptadores, fue propuesta por Alistair Cockburn. El objetivo principal es crear 
    sistemas de software que sean independientes de frameworks externos, bases de datos 
    y interfaces de usuario. El núcleo de la aplicación contiene la lógica de negocio 
    pura, mientras que los adaptadores manejan la comunicación con el mundo exterior.""",
    
    """Event Sourcing es un patrón arquitectónico donde los cambios de estado se 
    almacenan como una secuencia de eventos en lugar de persistir solo el estado actual. 
    Cada evento representa un hecho inmutable que ocurrió en el pasado. Esta aproximación 
    permite reconstruir el estado de la aplicación en cualquier momento reproduciendo 
    los eventos, facilita auditorías completas y habilita funcionalidades avanzadas 
    como time-travel debugging.""",
    
    """CQRS (Command Query Responsibility Segregation) separa las operaciones de lectura 
    y escritura en modelos diferentes. Los comandos modifican el estado del sistema pero 
    no retornan datos, mientras que las consultas retornan datos sin modificar el estado. 
    Esta separación permite optimizar independientemente las operaciones de lectura y 
    escritura, utilizar modelos de datos diferentes para cada caso, y escalar cada lado 
    de forma independiente.""",
    
    """Domain-Driven Design (DDD) es una aproximación al desarrollo de software que 
    enfatiza la colaboración entre expertos técnicos y de dominio para crear un modelo 
    conceptual compartido. Los conceptos clave incluyen Entidades, Value Objects, 
    Agregados, Repositorios y Bounded Contexts. DDD ayuda a manejar la complejidad 
    en sistemas grandes alineando el código con el lenguaje y conceptos del negocio.""",
    
    """La arquitectura de microservicios estructura una aplicación como colección de 
    servicios pequeños, autónomos y débilmente acoplados. Cada microservicio implementa 
    una capacidad de negocio específica, puede desplegarse independientemente, y 
    típicamente gestiona su propia base de datos. Esta arquitectura facilita la 
    escalabilidad, permite equipos independientes y tecnologías heterogéneas, pero 
    introduce complejidad en comunicación distribuida y consistencia de datos.""",
    
    """Clean Architecture, propuesta por Robert C. Martin, organiza el código en capas 
    concéntricas con dependencias que apuntan hacia el centro. La capa más interna 
    contiene entidades de negocio, rodeada por casos de uso, luego adaptadores de 
    interfaz, y finalmente frameworks y drivers en la capa externa. Esta estructura 
    hace que el código sea independiente de UI, bases de datos y frameworks externos, 
    facilitando testing y mantenimiento."""
]


# =============================================================================
# FUNCIÓN PRINCIPAL
# =============================================================================

def main():
    """Función principal que ejecuta el sistema RAG completo"""
    
    print("\n" + "="*70)
    print("SISTEMA RAG - RETRIEVAL-AUGMENTED GENERATION")
    print("="*70)
    print("Inicializando componentes...\n")
    
    # 1. Procesar documentos
    print("PASO 1: Procesamiento de Documentos")
    print("-" * 70)
    processor = DocumentProcessor(chunk_size=400, chunk_overlap=50)
    chunks = processor.process_documents(EXAMPLE_DOCUMENTS)
    
    # 2. Crear vector store
    print("\nPASO 2: Creación del Vector Store")
    print("-" * 70)
    vector_store = RAGVectorStore(collection_name="arquitectura_software")
    vector_store.create_vectorstore(chunks)
    
    # 3. Inicializar sistema RAG
    print("\nPASO 3: Inicialización del Sistema RAG")
    print("-" * 70)
    rag_system = RAGSystem(
        model_name="llama3.2",
        vector_store=vector_store
    )
    
    # 4. Ejecutar consultas de ejemplo
    print("\n" + "="*70)
    print("EJEMPLOS DE USO")
    print("="*70)
    
    examples = [
        "¿Qué es la arquitectura hexagonal y cuál es su objetivo?",
        "¿Cuál es la diferencia entre CQRS y Event Sourcing?",
        "¿Qué ventajas ofrece la arquitectura de microservicios?"
    ]
    
    for i, question in enumerate(examples, 1):
        print(f"\n{'='*70}")
        print(f"EJEMPLO {i}")
        print("="*70)
        print(f"❓ Pregunta: {question}\n")
        
        result = rag_system.query(question, k_documents=3, verbose=True)
        
        print("\n💡 RESPUESTA FINAL:")
        print("-" * 70)
        print(result['answer'])
        print("-" * 70)
        print(f"📊 Estadísticas:")
        print(f"   - Documentos recuperados: {len(result['retrieved_docs'])}")
        print(f"   - Tokens generados: {result['tokens_generated']}")
        print(f"   - Tiempo de generación: {result['generation_time']:.2f}s")
    
    # 5. Evaluación (opcional)
    print("\n" + "="*70)
    print("EVALUACIÓN DE CALIDAD")
    print("="*70)
    print("\n¿Deseas evaluar la calidad de las respuestas? (s/n): ", end="")
    
    try:
        choice = input().strip().lower()
        if choice == 's':
            evaluator = RAGEvaluator()
            
            # Evaluar el primer ejemplo
            result = rag_system.query(examples[0], k_documents=3, verbose=False)
            context = "\n\n".join([doc['content'] for doc in result['retrieved_docs']])
            
            eval_result = evaluator.comprehensive_evaluation(
                question=examples[0],
                answer=result['answer'],
                context=context
            )
            
            print("\nRESULTADOS DE EVALUACIÓN:")
            print("-" * 70)
            print(f"Faithfulness (fundamentación): {eval_result['faithfulness']:.2f}")
            print(f"Answer Relevancy (relevancia):  {eval_result['answer_relevancy']:.2f}")
            print(f"Score Compuesto:                {eval_result['composite_score']:.2f}")
            print(f"\n{eval_result['interpretation']}")
    except KeyboardInterrupt:
        print("\n")
    
    # 6. Modo interactivo
    print("\n" + "="*70)
    print("MODO INTERACTIVO")
    print("="*70)
    print("\n¿Deseas iniciar una sesión interactiva? (s/n): ", end="")
    
    try:
        choice = input().strip().lower()
        if choice == 's':
            rag_system.interactive_session()
        else:
            print("\n✓ Programa finalizado. ¡Hasta luego!")
    except KeyboardInterrupt:
        print("\n\n✓ Programa finalizado. ¡Hasta luego!")


# =============================================================================
# PUNTO DE ENTRADA
# =============================================================================

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n✗ Programa interrumpido por el usuario")
    except Exception as e:
        print(f"\n✗ Error fatal: {e}")
        import traceback
        traceback.print_exc()