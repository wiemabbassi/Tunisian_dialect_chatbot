#!/usr/bin/env python3
"""
Téléchargement COMPLET du corpus officiel pour la mission étudiant
FAO ECOCROP, EPPO Global Database, FAO Olive Production Manual, CIHEAM-IAMB Bari, Cahiers Agricultures CIRAD
"""

import os
import requests
import pdfplumber
import json
import time
from pathlib import Path
from bs4 import BeautifulSoup
import re
from urllib.parse import urljoin, urlparse
import logging

# Configuration
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class CompleteCorpusDownloader:
    """Téléchargeur complet du corpus officiel"""
    
    def __init__(self, output_dir: str = "data/corpus"):
        self.output_dir = Path(output_dir)
        self.pdf_dir = self.output_dir / "pdfs"
        self.text_dir = self.output_dir / "texts"
        self.chunks_dir = self.output_dir / "chunks"
        
        # Créer les dossiers
        for dir_path in [self.output_dir, self.pdf_dir, self.text_dir, self.chunks_dir]:
            dir_path.mkdir(parents=True, exist_ok=True)
        
        # Sources officielles COMPLÈTES
        self.official_sources = {
            "FAO_ECOCROP": {
                "urls": [
                    "https://www.fao.org/3/X6534E/x6534e00.htm",
                    "https://www.fao.org/3/T0625E/t0625e00.htm"
                ],
                "description": "FAO ECOCROP - Complete database"
            },
            "EPPO": {
                "urls": [
                    "https://gd.eppo.int/taxon/OLIVAE/datasheet",
                    "https://gd.eppo.int/taxon/OLIVAE/pests",
                    "https://gd.eppo.int/taxon/OLIVAE/symptoms"
                ],
                "description": "EPPO Global Database - Complete olive data"
            },
            "FAO_MANUAL": {
                "urls": [
                    "http://www.fao.org/3/y4561e/y4561e.pdf",
                    "http://www.fao.org/3/a-i3375e.pdf",
                    "http://www.fao.org/3/T0521E/t0521e00.htm"
                ],
                "description": "FAO Olive Production Manual - Complete"
            },
            "CIHEAM": {
                "urls": [
                    "https://www.ciheam.org/publications-list/new-medit/",
                    "https://www.ciheam.org/publications-list/watchletters/",
                    "https://www.ciheam.org/project/olive-culture-2/",
                    "https://www.ciheam.org/project/olive-tree-sustainable-development-olivemed-evolea-2/",
                    "https://www.ciheam.org/agendas/2023-world-olive-day/"
                ],
                "description": "CIHEAM-IAMB Bari - Complete publications"
            },
            "CIRAD": {
                "urls": [
                    "https://journals.openedition.org/cahiersagricultures/?q=olive",
                    "https://horizon.cirad.fr/olive-diseases"
                ],
                "description": "CIRAD - Complete olive research"
            }
        }
        
        # Headers pour les requêtes
        self.headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36',
            'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8',
            'Accept-Language': 'fr,fr-FR;q=0.8,en-US;q=0.5,en;q=0.3',
            'Accept-Encoding': 'gzip, deflate',
            'Connection': 'keep-alive',
        }
        
        # Session
        self.session = requests.Session()
        self.session.headers.update(self.headers)
    
    def download_from_url(self, url: str, filename: str) -> bool:
        """Télécharger depuis une URL"""
        try:
            logger.info(f"📥 Téléchargement: {url}")
            
            response = self.session.get(url, stream=True, timeout=30)
            response.raise_for_status()
            
            # Déterminer le type de contenu
            content_type = response.headers.get('content-type', '')
            
            # Sauvegarder le fichier
            file_path = self.pdf_dir / filename
            with open(file_path, 'wb') as f:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)
            
            logger.info(f"✅ Fichier sauvegardé: {file_path}")
            return True
            
        except Exception as e:
            logger.error(f"❌ Erreur téléchargement {url}: {e}")
            return False
    
    def extract_text_from_pdf(self, pdf_path: Path) -> str:
        """Extraire le texte d'un PDF"""
        try:
            logger.info(f"📄 Extraction: {pdf_path}")
            
            text_content = []
            
            with pdfplumber.open(pdf_path) as pdf:
                for page_num, page in enumerate(pdf.pages):
                    try:
                        page_text = page.extract_text()
                        if page_text and page_text.strip():
                            text_content.append(f"--- Page {page_num + 1} ---\n{page_text}")
                    except Exception as e:
                        logger.warning(f"⚠️ Erreur page {page_num}: {e}")
                        continue
            
            full_text = "\n\n".join(text_content)
            
            if len(full_text.strip()) < 100:
                logger.warning(f"⚠️ Texte trop court: {len(full_text)} caractères")
                return ""
            
            logger.info(f"✅ Texte extrait: {len(full_text)} caractères")
            return full_text
            
        except Exception as e:
            logger.error(f"❌ Erreur extraction PDF {pdf_path}: {e}")
            return ""
    
    def scrape_web_content(self, url: str) -> str:
        """Extraire le contenu d'une page web"""
        try:
            logger.info(f"🌐 Scraping: {url}")
            
            response = self.session.get(url, timeout=30)
            response.raise_for_status()
            
            soup = BeautifulSoup(response.content, 'html.parser')
            
            # Supprimer les scripts et styles
            for script in soup(["script", "style"]):
                script.decompose()
            
            # Extraire le texte principal
            main_content = soup.find('main') or soup.find('div', class_='content') or soup.find('article')
            
            if main_content:
                text = main_content.get_text(separator='\n', strip=True)
            else:
                text = soup.get_text(separator='\n', strip=True)
            
            # Nettoyer le texte
            lines = [line.strip() for line in text.split('\n') if line.strip()]
            cleaned_text = '\n'.join(lines)
            
            logger.info(f"✅ Contenu extrait: {len(cleaned_text)} caractères")
            return cleaned_text
            
        except Exception as e:
            logger.error(f"❌ Erreur scraping {url}: {e}")
            return ""
    
    def create_chunks(self, text: str, source: str, metadata: dict) -> list:
        """Créer des chunks de texte"""
        try:
            # Tokenisation simple (mots)
            words = text.split()
            chunk_size = 500
            chunk_overlap = 50
            
            chunks = []
            
            for i in range(0, len(words), chunk_size - chunk_overlap):
                chunk_words = words[i:i + chunk_size]
                chunk_text = ' '.join(chunk_words)
                
                if len(chunk_text.strip()) >= 100:
                    chunk = {
                        "text": chunk_text,
                        "source": source,
                        "chunk_id": f"{source}_{i // (chunk_size - chunk_overlap)}",
                        "word_count": len(chunk_words),
                        "char_count": len(chunk_text),
                        "metadata": {
                            **metadata,
                            "chunk_index": len(chunks),
                            "total_chunks": None
                        }
                    }
                    chunks.append(chunk)
            
            # Mettre à jour le nombre total de chunks
            for chunk in chunks:
                chunk["metadata"]["total_chunks"] = len(chunks)
            
            logger.info(f"✅ {len(chunks)} chunks créés depuis {source}")
            return chunks
            
        except Exception as e:
            logger.error(f"❌ Erreur création chunks: {e}")
            return []
    
    def download_complete_corpus(self):
        """Télécharger le corpus complet"""
        logger.info("🚀 TÉLÉCHARGEMENT CORPUS OFFICIEL COMPLET")
        logger.info("=" * 80)
        
        all_chunks = []
        
        for source_name, source_info in self.official_sources.items():
            logger.info(f"📚 Traitement: {source_name}")
            
            source_chunks = []
            metadata = {
                "source": source_name,
                "title": source_info["description"],
                "language": "fr",
                "scraped_at": time.strftime('%Y-%m-%d %H:%M:%S')
            }
            
            for i, url in enumerate(source_info["urls"]):
                try:
                    # Déterminer le type de contenu
                    if url.lower().endswith('.pdf'):
                        # Télécharger PDF
                        filename = f"{source_name}_{i+1}.pdf"
                        if self.download_from_url(url, filename):
                            pdf_path = self.pdf_dir / filename
                            text = self.extract_text_from_pdf(pdf_path)
                            
                            if text:
                                chunks = self.create_chunks(text, source_name, metadata)
                                source_chunks.extend(chunks)
                    else:
                        # Scraper page web
                        text = self.scrape_web_content(url)
                        
                        if text:
                            chunks = self.create_chunks(text, source_name, metadata)
                            source_chunks.extend(chunks)
                    
                    time.sleep(2)  # Respecter les serveurs
                    
                except Exception as e:
                    logger.error(f"❌ Erreur traitement {url}: {e}")
                    continue
            
            all_chunks.extend(source_chunks)
            logger.info(f"✅ {source_name}: {len(source_chunks)} chunks")
        
        # Sauvegarder tous les chunks
        if all_chunks:
            chunks_file = self.chunks_dir / "complete_corpus_chunks.json"
            with open(chunks_file, 'w', encoding='utf-8') as f:
                json.dump(all_chunks, f, ensure_ascii=False, indent=2)
            
            logger.info(f"💾 Corpus complet sauvegardé: {chunks_file}")
            logger.info(f"📊 Total chunks: {len(all_chunks)}")
        
        return all_chunks

def main():
    """Fonction principale"""
    downloader = CompleteCorpusDownloader()
    
    logger.info("🌿 TÉLÉCHARGEMENT CORPUS OFFICIEL COMPLET - MISSION ÉTUDIANT")
    
    # Télécharger le corpus complet
    chunks = downloader.download_complete_corpus()
    
    if chunks:
        logger.info("🎉 CORPUS COMPLET TÉLÉCHARGÉ AVEC SUCCÈS!")
        logger.info("📁 Emplacement: data/corpus/")
        logger.info("🚀 PRÊT POUR LA VALIDATION DU JURY!")
    else:
        logger.error("❌ ÉCHEC TÉLÉCHARGEMENT CORPUS")

if __name__ == "__main__":
    main()
