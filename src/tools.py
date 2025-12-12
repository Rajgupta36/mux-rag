import os
import io
import time
import glob
import base64
import logging
from pathlib import Path
from typing import List
from getpass import getpass

import fitz
import camelot
from PIL import Image
from dotenv import find_dotenv, load_dotenv

from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_experimental.text_splitter import SemanticChunker
from langchain.retrievers import ContextualCompressionRetriever
from langchain.retrievers.document_compressors import LLMListwiseRerank


class DocProcessor:
    """
    Processes documents: PDF parsing, semantic chunking, table extraction,
    and image extraction. Output is a list of LangChain `Document` objects.
    """

    def __init__(self) -> None:
        self.logger = Logger(
            log_file="../RAG_log.log", logger_name=__name__
        ).get_logger()

        self.retrieve_or_prompt_api_key()

        self.embed_model_name = "text-embedding-3-small"
        self.llm_name = "gpt-4o-mini"
        self.vision_model_name = "gpt-4o-mini"

        self.logger.info(f"Loading embedding model: {self.embed_model_name}")
        self.embed_model = OpenAIEmbeddings(model=self.embed_model_name)

        self.logger.info("Building semantic chunker")
        self.semantic_splitter = SemanticChunker(self.embed_model)

        self.logger.info(f"Loading chat model: {self.llm_name}")
        self.llm = ChatOpenAI(model=self.llm_name, timeout=2000)

        self.supported_extensions = [".pdf"]

    def retrieve_or_prompt_api_key(self):
        """Load OPENAI_API_KEY from .env or prompt the user."""
        load_dotenv(find_dotenv())
        if "OPENAI_API_KEY" not in os.environ:
            os.environ["OPENAI_API_KEY"] = getpass(
                "Please provide your OPENAI_API_KEY:"
            )

    def list_supported_files(self, inputPath):
        file_list = glob.glob(inputPath)
        return [f for f in file_list if Path(f).suffix in self.supported_extensions]

    def get_semantic_documents(self, files_to_process: List[str]) -> List[Document]:
        """Load each PDF with PyMuPDF, then semantically chunk it."""
        all_docs = []
        for idx, filepath in enumerate(files_to_process, start=1):
            self.logger.info(
                f"[semantic] ({idx}/{len(files_to_process)}) loading {filepath}"
            )
            loader = PyMuPDFLoader(filepath)
            pages = loader.load()
            self.logger.info(
                f"[semantic] ({idx}/{len(files_to_process)}) loaded {len(pages)} pages, chunking..."
            )
            full_text = "\n\n".join(p.page_content for p in pages)
            chunks = self.semantic_splitter.create_documents(
                [full_text],
                metadatas=[{"source_file": Path(filepath).stem, "type": "text"}],
            )
            self.logger.info(
                f"[semantic] ({idx}/{len(files_to_process)}) produced {len(chunks)} chunks"
            )
            all_docs.extend(chunks)
        return all_docs

    def extract_tables_from_files(self, files_to_process: List[str]):
        table_dfs_and_files = []
        for idx, path in enumerate(files_to_process, start=1):
            self.logger.info(
                f"[tables] ({idx}/{len(files_to_process)}) running camelot on {path}"
            )
            table_list = camelot.read_pdf(path, pages="all", suppress_stdout=True)
            self.logger.info(
                f"[tables] ({idx}/{len(files_to_process)}) found {len(table_list)} tables in {path}"
            )
            for table in table_list:
                table_dfs_and_files.append((table.df, Path(path).stem))
        return table_dfs_and_files

    def get_table_summaries(self, table_dfs_and_files):
        """Summarize each extracted table via OpenAI."""
        table_summaries = []
        total = len(table_dfs_and_files)
        for i, (df, file) in enumerate(table_dfs_and_files, start=1):
            self.logger.info(f"[tables] summarizing table {i}/{total} from {file}")
            df_html = df.to_html()
            response = self.llm.invoke(
                f"Write a summary of the following HTML table, extract its values and link them: {df_html}"
            )
            table_summaries.append((response.content, file))
            self.logger.info(f"[tables] done table {i}/{total}")
        return table_summaries

    def get_table_documents(self, files_to_process: List[str]) -> List[Document]:
        self.logger.info("[tables] extracting tables from files")
        table_dfs_and_files = self.extract_tables_from_files(files_to_process)
        self.logger.info(
            f"[tables] {len(table_dfs_and_files)} total tables extracted, starting summaries"
        )
        table_summaries = self.get_table_summaries(table_dfs_and_files)
        return [
            Document(
                page_content=summary,
                metadata={"source_file": file, "type": "table"},
            )
            for summary, file in table_summaries
        ]

    def extract_images_from_files(self, files_to_process, save_dir=""):
        os.makedirs(save_dir, exist_ok=True)
        for idx, filepath in enumerate(files_to_process, start=1):
            self.logger.info(
                f"[images] ({idx}/{len(files_to_process)}) opening {filepath} for image extraction"
            )
            doc = fitz.open(filepath)
            saved = 0
            for page_number in range(len(doc)):
                page = doc[page_number]
                for image_index, img in enumerate(page.get_images(), start=1):
                    xref = img[0]
                    base_image = doc.extract_image(xref)
                    image_bytes = base_image["image"]
                    pil_image = Image.open(io.BytesIO(image_bytes))
                    image_name = (
                        f"{Path(save_dir).joinpath(Path(filepath).stem)}"
                        f"-p{page_number}-{image_index}.png"
                    )
                    pil_image.save(image_name)
                    saved += 1
            self.logger.info(
                f"[images] ({idx}/{len(files_to_process)}) saved {saved} images from {filepath}"
            )

    def _encode_image_b64(self, img_path: str) -> str:
        with open(img_path, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")

    def get_image_summaries(self, image_paths: List[str]) -> List[str]:
        """Summarize images via OpenAI vision (gpt-4o-mini)."""
        image_summaries = []
        total = len(image_paths)
        prompt_text = (
            "You are a detail-oriented and meticulous assistant that can extract "
            "meaningful and important information from figures. Please provide a "
            "summary of the information contained in this figure."
        )

        vision_llm = ChatOpenAI(model=self.vision_model_name, timeout=2000)

        for i, img_path in enumerate(image_paths, start=1):
            self.logger.info(f"[images] summarizing image {i}/{total}: {img_path}")
            b64 = self._encode_image_b64(img_path)
            message = HumanMessage(
                content=[
                    {"type": "text", "text": prompt_text},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{b64}"},
                    },
                ]
            )

            retries = 0
            while True:
                try:
                    response = vision_llm.invoke([message])
                    break
                except Exception as e:
                    retries += 1
                    self.logger.warning(
                        f"[images] image {i}/{total} retry {retries} after error: {e}"
                    )
                    if retries >= 3:
                        self.logger.error(
                            f"[images] giving up on image {i}/{total} after {retries} retries"
                        )
                        response = type("R", (), {"content": ""})()
                        break
                    time.sleep(2)

            image_summaries.append(response.content)
            self.logger.info(f"[images] done image {i}/{total}")

        return image_summaries

    def get_image_documents(self, files_to_process: List[str]) -> List[Document]:
        image_docs = []
        self.logger.info("[images] extracting raw images from PDFs")
        self.extract_images_from_files(files_to_process, save_dir="data_images/")
        image_paths = glob.glob("data_images/*.png")
        self.logger.info(
            f"[images] {len(image_paths)} images on disk, starting vision summaries"
        )
        image_summaries = self.get_image_summaries(image_paths)

        for summary, image_path in zip(image_summaries, image_paths):
            page_num = image_path.split("-p")[-1].split("-")[0]
            source_file = Path(image_path.split("-p")[0]).stem
            image_docs.append(
                Document(
                    page_content=summary,
                    metadata={
                        "image_path": image_path,
                        "source_file": source_file,
                        "page_number": page_num,
                        "type": "image",
                    },
                )
            )
        return image_docs


class QueryEngine:
    """
    Builds a LangChain retrieval chain over text, table, and image documents.
    """

    def __init__(self) -> None:
        self.logger = Logger(
            log_file="../RAG_log.log", logger_name=__name__
        ).get_logger()
        self.doc_processor = DocProcessor()

    def build_recursive_retriever(self, files_to_process, top_k: int = 10):
        # Step 1: text
        self.logger.info("Step 1/6: extracting semantic text documents")
        semantic_docs = self.doc_processor.get_semantic_documents(files_to_process)
        self.logger.info(f"Step 1/6 done: {len(semantic_docs)} text docs")

        # Step 2: images
        self.logger.info("Step 2/6: extracting and summarizing image documents")
        image_docs = self.doc_processor.get_image_documents(files_to_process)
        self.logger.info(f"Step 2/6 done: {len(image_docs)} image docs")

        # Step 3: tables
        self.logger.info("Step 3/6: extracting and summarizing table documents")
        table_docs = self.doc_processor.get_table_documents(files_to_process)
        self.logger.info(f"Step 3/6 done: {len(table_docs)} table docs")

        all_docs = semantic_docs + image_docs + table_docs
        self.logger.info(f"Total docs to embed: {len(all_docs)}")

        # Step 4: in-memory vector store
        self.logger.info("Step 4/6: building in-memory vector store (embedding all docs)")
        vector_store = InMemoryVectorStore.from_documents(
            documents=all_docs,
            embedding=self.doc_processor.embed_model,
        )
        base_retriever = vector_store.as_retriever(search_kwargs={"k": top_k})
        self.logger.info("Step 4/6 done: vector store ready")

        # Step 5: LLM-based reranking
        self.logger.info("Step 5/6: setting up LLM reranker")
        reranker = LLMListwiseRerank.from_llm(
            llm=self.doc_processor.llm,
            top_n=3,
        )
        retriever = ContextualCompressionRetriever(
            base_compressor=reranker,
            base_retriever=base_retriever,
        )
        self.logger.info("Step 5/6 done: reranker ready")

        # Step 6: prompt + chain
        self.logger.info("Step 6/6: assembling prompt + chain")
        prompt = ChatPromptTemplate.from_template(
            "Answer the question based only on the following context. "
            "If the answer cannot be found in the context, say so.\n\n"
            "Context:\n{context}\n\n"
            "Question: {question}\n\n"
            "Answer:"
        )

        def format_docs(docs):
            return "\n\n".join(d.page_content for d in docs)

        chain = (
            {"context": retriever | format_docs, "question": RunnablePassthrough()}
            | prompt
            | self.doc_processor.llm
            | StrOutputParser()
        )

        self.logger.info("Step 6/6 done: chain assembled")
        return chain


class Logger:
    def __init__(
        self,
        log_file: str,
        logger_name: str,
        log_level: int = logging.INFO,
    ):
        self.logger = logging.getLogger(logger_name)
        self.logger.setLevel(log_level)

        if not self.logger.handlers:
            formatter = logging.Formatter(
                "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
            )

            fhandler = logging.FileHandler(filename=log_file, mode="w")
            fhandler.setFormatter(formatter)
            self.logger.addHandler(fhandler)

            shandler = logging.StreamHandler()
            shandler.setFormatter(formatter)
            self.logger.addHandler(shandler)

    def get_logger(self):
        return self.logger
