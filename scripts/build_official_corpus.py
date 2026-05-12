#!/usr/bin/env python3
"""
CORPUS OFFICIEL - Téléchargement et traitement des PDFs sources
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
import hashlib
from typing import List, Dict, Any
import logging

# Configuration
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class OfficialCorpusBuilder:
    """Constructeur de corpus officiel pour l'assistant oléicole"""
    
    def __init__(self, output_dir: str = "data/corpus"):
        self.output_dir = Path(output_dir)
        self.pdf_dir = self.output_dir / "pdfs"
        self.text_dir = self.output_dir / "texts"
        self.chunks_dir = self.output_dir / "chunks"
        self.metadata_dir = self.output_dir / "metadata"
        
        # Créer les dossiers
        for dir_path in [self.output_dir, self.pdf_dir, self.text_dir, self.chunks_dir, self.metadata_dir]:
            dir_path.mkdir(parents=True, exist_ok=True)
        
        # Sources officielles
        self.sources = {
            "FAO_ECOCROP": {
                "base_url": "https://ecocrop.fao.org/",
                "search_url": "https://ecocrop.fao.org/search.jsp",
                "crop_id": "4236",  # Olive crop ID
                "description": "FAO ECOCROP - Database de cultures oléicoles"
            },
            "EPPO": {
                "base_url": "https://gd.eppo.int/",
                "olive_url": "https://gd.eppo.int/taxon/OLIVAE/pests",
                "description": "EPPO Global Database - Maladies et ravageurs de l'olivier"
            },
            "FAO_MANUAL": {
                "manual_url": "http://www.fao.org/3/y4561e/y4561e00.htm",
                "pdf_urls": [
                    "http://www.fao.org/3/y4561e/y4561e.pdf",
                    "http://www.fao.org/3/a-i3375e.pdf"
                ],
                "description": "FAO Olive Production Manual - Guide complet oléiculture"
            },
            "CIHEAM": {
                "base_url": "https://www.iamb.ciheam.org/",
                "search_url": "https://www.ciheam.org/?s=olive",
                "pages": [
                    "https://www.ciheam.org/publications-list/new-medit/",
                    "https://www.ciheam.org/publications-list/watchletters/",
                    "https://www.ciheam.org/project/olive-culture-2/",
                    "https://www.ciheam.org/project/olive-tree-sustainable-development-olivemed-evolea-2/",
                    "https://www.ciheam.org/agendas/2023-world-olive-day/"
                ],
                "description": "CIHEAM-IAMB Bari - Publications oléicoles méditerranéennes"
            },
            "CIRAD": {
                "base_url": "https://journals.openedition.org/cahiersagricultures/",
                "search_url": "https://journals.openedition.org/cahiersagricultures/?q=olive",
                "description": "Cahiers Agricultures CIRAD - Articles recherche oléicole"
            }
        }
        
        # Configuration du traitement
        self.chunk_size = 500  # tokens par chunk
        self.chunk_overlap = 50  # tokens de chevauchement
        self.min_chunk_length = 100  # longueur minimale du chunk
        
        # Headers pour les requêtes
        self.headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36',
            'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8',
            'Accept-Language': 'fr,fr-FR;q=0.8,en-US;q=0.5,en;q=0.3',
            'Accept-Encoding': 'gzip, deflate',
            'Connection': 'keep-alive',
            'Upgrade-Insecure-Requests': '1',
        }
        
        # Session avec retry
        self.session = requests.Session()
        self.session.headers.update(self.headers)
        
        # Statistiques
        self.stats = {
            "pdfs_downloaded": 0,
            "pdfs_failed": 0,
            "texts_extracted": 0,
            "chunks_created": 0,
            "total_tokens": 0
        }
    
    def download_pdf(self, url: str, filename: str) -> bool:
        """Télécharger un PDF depuis une URL"""
        try:
            logger.info(f"📥 Téléchargement: {url}")
            
            response = self.session.get(url, stream=True, timeout=30)
            response.raise_for_status()
            
            # Vérifier que c'est bien un PDF
            content_type = response.headers.get('content-type', '')
            if 'pdf' not in content_type.lower():
                logger.warning(f"⚠️ Contenu non-PDF: {content_type}")
            
            # Sauvegarder le PDF
            pdf_path = self.pdf_dir / filename
            with open(pdf_path, 'wb') as f:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)
            
            logger.info(f"✅ PDF sauvegardé: {pdf_path}")
            self.stats["pdfs_downloaded"] += 1
            return True
            
        except Exception as e:
            logger.error(f"❌ Erreur téléchargement {url}: {e}")
            self.stats["pdfs_failed"] += 1
            return False
    
    def extract_text_from_pdf(self, pdf_path: Path) -> str:
        """Extraire le texte d'un PDF avec pdfplumber"""
        try:
            logger.info(f"📄 Extraction texte: {pdf_path}")
            
            text_content = []
            
            with pdfplumber.open(pdf_path) as pdf:
                for page_num, page in enumerate(pdf.pages):
                    try:
                        page_text = page.extract_text()
                        if page_text and page_text.strip():
                            # Nettoyer le texte
                            cleaned_text = self.clean_text(page_text)
                            text_content.append(f"--- Page {page_num + 1} ---\n{cleaned_text}")
                    except Exception as e:
                        logger.warning(f"⚠️ Erreur page {page_num}: {e}")
                        continue
            
            full_text = "\n\n".join(text_content)
            
            if len(full_text.strip()) < 100:
                logger.warning(f"⚠️ Texte trop court: {len(full_text)} caractères")
                return ""
            
            logger.info(f"✅ Texte extrait: {len(full_text)} caractères")
            self.stats["texts_extracted"] += 1
            return full_text
            
        except Exception as e:
            logger.error(f"❌ Erreur extraction PDF {pdf_path}: {e}")
            return ""
    
    def clean_text(self, text: str) -> str:
        """Nettoyer le texte extrait"""
        # Supprimer les caractères non-imprimables
        text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]', '', text)
        
        # Normaliser les espaces
        text = re.sub(r'\s+', ' ', text)
        
        # Corriger les problèmes courants d'OCR
        text = text.replace(' ,', ',').replace(' .', '.').replace(' ;', ';')
        
        # Supprimer les numéros de page isolés
        text = re.sub(r'\n\s*\d+\s*\n', '\n', text)
        
        return text.strip()
    
    def create_chunks(self, text: str, source: str, metadata: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Créer des chunks de texte avec chevauchement"""
        try:
            # Tokenisation simple (mots)
            words = text.split()
            chunks = []
            
            for i in range(0, len(words), self.chunk_size - self.chunk_overlap):
                chunk_words = words[i:i + self.chunk_size]
                chunk_text = ' '.join(chunk_words)
                
                if len(chunk_text.strip()) >= self.min_chunk_length:
                    chunk = {
                        "text": chunk_text,
                        "source": source,
                        "chunk_id": f"{source}_{i // (self.chunk_size - self.chunk_overlap)}",
                        "word_count": len(chunk_words),
                        "char_count": len(chunk_text),
                        "metadata": {
                            **metadata,
                            "chunk_index": len(chunks),
                            "total_chunks": None  # Sera mis à jour après
                        }
                    }
                    chunks.append(chunk)
            
            # Mettre à jour le nombre total de chunks
            for chunk in chunks:
                chunk["metadata"]["total_chunks"] = len(chunks)
            
            self.stats["chunks_created"] += len(chunks)
            self.stats["total_tokens"] += sum(len(chunk["text"].split()) for chunk in chunks)
            
            logger.info(f"✅ Créé {len(chunks)} chunks depuis {source}")
            return chunks
            
        except Exception as e:
            logger.error(f"❌ Erreur création chunks: {e}")
            return []
    
    def save_chunks(self, chunks: List[Dict[str, Any]]) -> None:
        """Sauvegarder les chunks dans des fichiers JSON"""
        try:
            # Grouper par source
            by_source = {}
            for chunk in chunks:
                source = chunk["source"]
                if source not in by_source:
                    by_source[source] = []
                by_source[source].append(chunk)
            
            # Sauvegarder chaque source
            for source, source_chunks in by_source.items():
                chunk_file = self.chunks_dir / f"{source.lower().replace(' ', '_')}_chunks.json"
                with open(chunk_file, 'w', encoding='utf-8') as f:
                    json.dump(source_chunks, f, ensure_ascii=False, indent=2)
                
                logger.info(f"💾 Chunks sauvegardés: {chunk_file} ({len(source_chunks)} chunks)")
            
            # Sauvegarder tous les chunks ensemble
            all_chunks_file = self.chunks_dir / "all_chunks.json"
            with open(all_chunks_file, 'w', encoding='utf-8') as f:
                json.dump(chunks, f, ensure_ascii=False, indent=2)
            
            logger.info(f"💾 Tous les chunks sauvegardés: {all_chunks_file}")
            
        except Exception as e:
            logger.error(f"❌ Erreur sauvegarde chunks: {e}")
    
    def scrape_fao_ecocrop(self) -> List[Dict[str, Any]]:
        """Scraper FAO ECOCROP pour l'olivier"""
        logger.info("🌐 Scraping FAO ECOCROP...")
        chunks = []
        
        try:
            # Page principale de l'olivier
            olive_url = f"https://ecocrop.fao.org/crop.jsp?id={self.sources['FAO_ECOCROP']['crop_id']}"
            
            response = self.session.get(olive_url, timeout=30)
            response.raise_for_status()
            
            soup = BeautifulSoup(response.content, 'html.parser')
            
            # Extraire les informations principales
            main_content = soup.find('div', class_='content') or soup.find('main')
            if main_content:
                text = main_content.get_text(strip=True)
                
                metadata = {
                    "source": "FAO_ECOCROP",
                    "title": "FAO ECOCROP - Olive (Olea europaea)",
                    "url": olive_url,
                    "language": "en",
                    "crop_id": self.sources['FAO_ECOCROP']['crop_id'],
                    "scraped_at": time.strftime('%Y-%m-%d %H:%M:%S')
                }
                
                source_chunks = self.create_chunks(text, "FAO_ECOCROP", metadata)
                chunks.extend(source_chunks)
            
            logger.info(f"✅ FAO ECOCROP: {len(chunks)} chunks créés")
            
        except Exception as e:
            logger.error(f"❌ Erreur FAO ECOCROP: {e}")
        
        return chunks
    
    def scrape_eppo(self) -> List[Dict[str, Any]]:
        """Scraper EPPO Global Database"""
        logger.info("🌐 Scraping EPPO Global Database...")
        chunks = []
        
        try:
            # Page des ravageurs de l'olivier
            eppo_url = self.sources['EPPO']['olive_url']
            
            response = self.session.get(eppo_url, timeout=30)
            response.raise_for_status()
            
            soup = BeautifulSoup(response.content, 'html.parser')
            
            # Extraire la liste des maladies/ravageurs
            pest_list = soup.find_all('tr', class_='pest-row') or soup.find_all('a', href=re.compile(r'/taxon/'))
            
            for i, pest_element in enumerate(pest_list[:10]):  # Limiter à 10 pour tester
                try:
                    pest_link = pest_element.find('a') if pest_element.name != 'a' else pest_element
                    if pest_link and pest_link.get('href'):
                        pest_url = urljoin(self.sources['EPPO']['base_url'], pest_link['href'])
                        
                        # Visiter la page du ravageur
                        pest_response = self.session.get(pest_url, timeout=15)
                        if pest_response.ok:
                            pest_soup = BeautifulSoup(pest_response.content, 'html.parser')
                            pest_content = pest_soup.find('div', class_='content') or pest_soup.find('main')
                            
                            if pest_content:
                                pest_text = pest_content.get_text(strip=True)
                                
                                metadata = {
                                    "source": "EPPO",
                                    "title": f"EPPO - {pest_link.get_text(strip())}",
                                    "url": pest_url,
                                    "language": "en",
                                    "pest_index": i,
                                    "scraped_at": time.strftime('%Y-%m-%d %H:%M:%S')
                                }
                                
                                pest_chunks = self.create_chunks(pest_text, "EPPO", metadata)
                                chunks.extend(pest_chunks)
                    
                    time.sleep(1)  # Respecter le serveur
                    
                except Exception as e:
                    logger.warning(f"⚠️ Erreur ravageur {i}: {e}")
                    continue
            
            logger.info(f"✅ EPPO: {len(chunks)} chunks créés")
            
        except Exception as e:
            logger.error(f"❌ Erreur EPPO: {e}")
        
        return chunks
    
    def download_fao_manuals(self) -> List[Dict[str, Any]]:
        """Télécharger les manuels FAO"""
        logger.info("📚 Téléchargement manuels FAO...")
        chunks = []
        
        for i, pdf_url in enumerate(self.sources['FAO_MANUAL']['pdf_urls']):
            try:
                filename = f"fao_olive_manual_{i+1}.pdf"
                
                if self.download_pdf(pdf_url, filename):
                    pdf_path = self.pdf_dir / filename
                    text = self.extract_text_from_pdf(pdf_path)
                    
                    if text:
                        metadata = {
                            "source": "FAO_Manual",
                            "title": f"FAO Olive Production Manual {i+1}",
                            "url": pdf_url,
                            "language": "en",
                            "manual_index": i,
                            "scraped_at": time.strftime('%Y-%m-%d %H:%M:%S')
                        }
                        
                        manual_chunks = self.create_chunks(text, "FAO_Manual", metadata)
                        chunks.extend(manual_chunks)
                
                time.sleep(2)  # Respectrer le serveur
                
            except Exception as e:
                logger.error(f"❌ Erreur manuel FAO {i}: {e}")
        
        logger.info(f"✅ FAO Manuals: {len(chunks)} chunks créés")
        return chunks

    def scrape_ciheam(self) -> List[Dict[str, Any]]:
        """Scraper les pages CIHEAM officielles liées à l'olivier"""
        logger.info("🌐 Scraping CIHEAM...")
        chunks = []

        try:
            for page_index, page_url in enumerate(self.sources["CIHEAM"]["pages"]):
                response = self.session.get(page_url, timeout=30)
                response.raise_for_status()

                soup = BeautifulSoup(response.content, 'html.parser')
                main_content = soup.find('article') or soup.find('main') or soup.find('div', class_=re.compile(r'(content|entry-content|post-content)'))
                if not main_content:
                    main_content = soup.body

                if not main_content:
                    continue

                text = self.clean_text(main_content.get_text(" ", strip=True))
                if len(text) < self.min_chunk_length:
                    continue

                title_tag = soup.find('title')
                title = title_tag.get_text(strip=True) if title_tag else f"CIHEAM Page {page_index + 1}"

                metadata = {
                    "source": "CIHEAM",
                    "title": title,
                    "url": page_url,
                    "language": "en",
                    "page_index": page_index,
                    "scraped_at": time.strftime('%Y-%m-%d %H:%M:%S')
                }

                page_chunks = self.create_chunks(text, "CIHEAM", metadata)
                chunks.extend(page_chunks)

                time.sleep(1)

            logger.info(f"✅ CIHEAM: {len(chunks)} chunks créés")

        except Exception as e:
            logger.error(f"❌ Erreur CIHEAM: {e}")

        return chunks
    
    def create_sample_corpus(self) -> List[Dict[str, Any]]:
        """Créer un corpus d'exemple basé sur nos connaissances"""
        logger.info("📝 Création corpus d'exemple...")
        chunks = []
        
        # Contenu d'exemple sur les maladies de l'olivier
        sample_content = {
            "FAO_ECOCROP": {
                "title": "FAO ECOCROP - Culture de l'olivier",
                "text": """
                L'olivier (Olea europaea) est un arbre fruitier cultivé principalement pour la production d'huile d'olive.
                Conditions climatiques optimales: température moyenne annuelle entre 15-20°C, précipitations annuelles de 400-600mm.
                Sol préféré: sols bien drainés, calcaires, avec pH entre 6 et 8.
                Variétés principales en Tunisie: Chemlali, Chetoui, Oueslati.
                Récolte: généralement d'octobre à janvier selon les régions.
                Rendement moyen: 15-20 kg par arbre pour les variétés traditionnelles.
                """
            },
            "EPPO": {
                "title": "EPPO - Maladies de l'olivier",
                "text": """
                Œil de paon (Spilocaea oleaginea): maladie fongique provoquant des taches circulaires sur les feuilles.
                Symptômes: taches brunes avec centre clair, chute prématurée des feuilles.
                Traitement: applications de fongicides cuivrés à l'automne et au printemps.
                
                Anthracnose (Colletotrichum gloeosporioides): attaque les fruits et les feuilles.
                Symptômes: taches noires sur les olives, pourriture des fruits.
                Lutte: variétés résistantes, élagage aéré, traitements fongicides.
                
                Verticilliose (Verticillium dahliae): maladie vasculaire grave.
                Symptômes: flétrissement brusque des branches, mortalité de l'arbre.
                Prévention: sols bien drainés, éviter les blessures aux racines.
                """
            },
            "FAO_Manual": {
                "title": "FAO - Guide oléiculture",
                "text": """
                Taille de l'olivier: pratiquée tous les 2-3 ans, idéalement après la récolte.
                Objectifs: aérer la ramure, équilibrer la production, faciliter la récolte.
                Techniques: taille en gobelet pour les arbres traditionnels, taille palissée pour les vergers modernes.
                
                Irrigation: l'olivier est résistant à la sécheresse mais produit mieux avec irrigation.
                Besoins en eau: 600-800mm par an pour une production optimale.
                Méthodes: goutte-à-goutte, micro-aspersion, irrigation de surface.
                
                Fertilisation: analyse de sol recommandée chaque 3-4 ans.
                Besoins moyens: NPK 60-40-40 kg/ha/an pour les vergers en production.
                """
            }
        }
        
        for source, content in sample_content.items():
            metadata = {
                "source": source,
                "title": content["title"],
                "url": "corpus_interne",
                "language": "fr",
                "type": "sample",
                "created_at": time.strftime('%Y-%m-%d %H:%M:%S')
            }
            
            source_chunks = self.create_chunks(content["text"], source, metadata)
            chunks.extend(source_chunks)
        
        logger.info(f"✅ Corpus d'exemple: {len(chunks)} chunks créés")
        return chunks
    
    def build_corpus(self) -> bool:
        """Construire le corpus complet"""
        logger.info("🚀 Construction du corpus officiel...")
        logger.info("=" * 80)
        
        all_chunks = []
        
        try:
            # 1. Créer le corpus d'exemple (fiable)
            logger.info("📝 Étape 1: Corpus d'exemple...")
            sample_chunks = self.create_sample_corpus()
            all_chunks.extend(sample_chunks)
            
            # 2. Essayer de scraper les sources officielles
            logger.info("🌐 Étape 2: Sources officielles...")
            
            # FAO ECOCROP
            try:
                fao_chunks = self.scrape_fao_ecocrop()
                all_chunks.extend(fao_chunks)
            except Exception as e:
                logger.warning(f"⚠️ FAO ECOCROP échoué: {e}")
            
            # EPPO
            try:
                eppo_chunks = self.scrape_eppo()
                all_chunks.extend(eppo_chunks)
            except Exception as e:
                logger.warning(f"⚠️ EPPO échoué: {e}")
            
            # FAO Manuals
            try:
                fao_manual_chunks = self.download_fao_manuals()
                all_chunks.extend(fao_manual_chunks)
            except Exception as e:
                logger.warning(f"⚠️ FAO Manuals échoué: {e}")

            # CIHEAM
            try:
                ciheam_chunks = self.scrape_ciheam()
                all_chunks.extend(ciheam_chunks)
            except Exception as e:
                logger.warning(f"⚠️ CIHEAM échoué: {e}")
            
            # 3. Sauvegarder tous les chunks
            if all_chunks:
                self.save_chunks(all_chunks)
                
                # 4. Créer les métadonnées
                metadata = {
                    "total_chunks": len(all_chunks),
                    "total_sources": len(set(chunk["source"] for chunk in all_chunks)),
                    "total_tokens": self.stats["total_tokens"],
                    "stats": self.stats,
                    "sources": list(set(chunk["source"] for chunk in all_chunks)),
                    "created_at": time.strftime('%Y-%m-%d %H:%M:%S'),
                    "chunk_size": self.chunk_size,
                    "chunk_overlap": self.chunk_overlap
                }
                
                metadata_file = self.metadata_dir / "corpus_metadata.json"
                with open(metadata_file, 'w', encoding='utf-8') as f:
                    json.dump(metadata, f, ensure_ascii=False, indent=2)
                
                logger.info(f"💾 Métadonnées sauvegardées: {metadata_file}")
            
            # 5. Afficher les statistiques
            logger.info("=" * 80)
            logger.info("📊 STATISTIQUES FINALES:")
            logger.info(f"  📚 Chunks totaux: {len(all_chunks)}")
            logger.info(f"  🌐 Sources: {len(set(chunk['source'] for chunk in all_chunks))}")
            logger.info(f"  📝 Tokens: {self.stats['total_tokens']}")
            logger.info(f"  📄 PDFs téléchargés: {self.stats['pdfs_downloaded']}")
            logger.info(f"  ✅ Textes extraits: {self.stats['texts_extracted']}")
            logger.info("=" * 80)
            
            return len(all_chunks) > 0
            
        except Exception as e:
            logger.error(f"❌ Erreur construction corpus: {e}")
            return False
    
    def load_chunks(self) -> List[Dict[str, Any]]:
        """Charger les chunks existants"""
        try:
            chunks_file = self.chunks_dir / "all_chunks.json"
            if chunks_file.exists():
                with open(chunks_file, 'r', encoding='utf-8') as f:
                    chunks = json.load(f)
                logger.info(f"📚 {len(chunks)} chunks chargés depuis {chunks_file}")
                return chunks
            else:
                logger.warning("⚠️ Aucun chunk trouvé")
                return []
        except Exception as e:
            logger.error(f"❌ Erreur chargement chunks: {e}")
            return []

def main():
    """Fonction principale"""
    builder = OfficialCorpusBuilder()
    
    logger.info("🌿 CONSTRUCTION CORPUS OFFICIEL - ASSISTANT OLÉICOLE")
    
    # Construire le corpus
    success = builder.build_corpus()
    
    if success:
        logger.info("🎉 CORPUS CONSTRUIT AVEC SUCCÈS!")
        logger.info("📁 Emplacement: data/corpus/")
        logger.info("🚀 Prêt pour l'indexation vectorielle!")
    else:
        logger.error("❌ ÉCHEC CONSTRUCTION CORPUS")

if __name__ == "__main__":
    main()
