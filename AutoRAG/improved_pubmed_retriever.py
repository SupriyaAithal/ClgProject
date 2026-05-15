#!/usr/bin/env python3
"""
Improved PubMed Retriever for Model Comparison Workflow

This module provides enhanced functionality to search PubMed and retrieve document abstracts
with better control over search parameters and more accurate results matching the website.
"""

import json
import time
import requests
from typing import List, Dict, Optional
from datetime import datetime
from enum import Enum


class SearchField(Enum):
    """PubMed search field options."""
    ALL_FIELDS = "All Fields"
    TITLE_ABSTRACT = "Title/Abstract"
    TITLE = "Title"
    ABSTRACT = "Abstract"
    AUTHOR = "Author"
    AUTHOR_FIRST = "First Author"
    AUTHOR_LAST = "Last Author"
    JOURNAL = "Journal"
    AFFILIATION = "Affiliation"
    MESH_TERMS = "MeSH Terms"
    MESH_MAJOR = "MeSH Major Topic"
    PUBLICATION_TYPE = "Publication Type"
    LANGUAGE = "Language"
    GRANT_NUMBER = "Grant Number"
    DATE_PUBLICATION = "Date - Publication"
    DATE_COMPLETION = "Date - Completion"
    DATE_REVISION = "Date - Revision"
    DATE_ENTREZ = "Date - Entrez"
    DATE_MESH = "Date - MeSH"
    BOOK = "Book"
    CONFLICT_INTEREST = "Conflict of Interest Statements"
    INVESTIGATOR = "Investigator"
    LOCATION_ID = "Location ID"
    PAGINATION = "Pagination"
    SECONDARY_SOURCE_ID = "Secondary Source ID"
    SUBSET = "Subset"
    TEXT_WORD = "Text Word"
    TRANSLITERATED_TITLE = "Transliterated Title"


class ImprovedPubMedDocument:
    """Enhanced document class for PubMed results"""
    
    def __init__(self, pmid: str, title: str, abstract: str, authors: List[str] = None, 
                 journal: str = None, publication_date: str = None, doi: str = None,
                 mesh_terms: List[str] = None, keywords: List[str] = None):
        self.pmid = pmid
        self.title = title
        self.abstract = abstract
        self.authors = authors or []
        self.journal = journal
        self.publication_date = publication_date
        self.doi = doi
        self.mesh_terms = mesh_terms or []
        self.keywords = keywords or []
        self.source = "pubmed"
        self.url = f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"
        
    def get_content(self) -> str:
        """Get full text content for processing"""
        content_parts = []
        if self.title:
            content_parts.append(f"Title: {self.title}")
        if self.abstract:
            content_parts.append(f"Abstract: {self.abstract}")
        return "\n\n".join(content_parts)
    
    def to_dict(self) -> Dict:
        """Convert to dictionary for serialization"""
        return {
            'pmid': self.pmid,
            'title': self.title,
            'abstract': self.abstract,
            'authors': self.authors,
            'journal': self.journal,
            'publication_date': self.publication_date,
            'doi': self.doi,
            'mesh_terms': self.mesh_terms,
            'keywords': self.keywords,
            'source': self.source,
            'content': self.get_content(),
            'url': self.url
        }


class ImprovedPubMedRetriever:
    """Enhanced PubMed retriever with better search control"""
    
    def __init__(self, email: str = None, api_key: str = None):
        self.email = email or "user@example.com"
        self.api_key = api_key
        self.base_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
        
    def build_search_query(self, query: str, search_field: SearchField = SearchField.ALL_FIELDS,
                          date_range: str = None, sort_by: str = "relevance") -> str:
        """
        Build a PubMed search query with proper syntax.
        
        Args:
            query: Search query
            search_field: Which field to search in
            date_range: Date range in format "2023:2024"
            sort_by: Sort order ("relevance", "date", "author", "journal")
            
        Returns:
            Formatted search query
        """
        # Build the base query with field specification
        if search_field == SearchField.ALL_FIELDS:
            base_query = query
        else:
            field_suffix = f"[{search_field.value}]"
            base_query = f"{query}{field_suffix}"
        
        # Add date range if specified
        if date_range:
            start_year, end_year = date_range.split(':')
            date_query = f"({start_year}/01/01:{end_year}/12/31[Date - Publication])"
            base_query = f"{base_query} AND {date_query}"
        
        return base_query
    
    def search_pubmed(self, query: str, max_results: int = 100, 
                     search_field: SearchField = SearchField.ALL_FIELDS,
                     date_range: str = None, sort_by: str = "relevance") -> List[str]:
        """
        Search PubMed and return list of PMIDs with enhanced control.
        
        Args:
            query: Search query
            max_results: Maximum number of results
            search_field: Which field to search in
            date_range: Date range in format "2023:2024"
            sort_by: Sort order ("relevance", "date", "author", "journal")
            
        Returns:
            List of PMIDs
        """
        # Build the search query
        search_query = self.build_search_query(query, search_field, date_range, sort_by)
        
        # Construct search URL
        search_url = f"{self.base_url}esearch.fcgi"
        params = {
            'db': 'pubmed',
            'term': search_query,
            'retmax': max_results,
            'retmode': 'json',
            'email': self.email,
            'tool': 'model_comparison_workflow',
            'sort': sort_by
        }
        
        if self.api_key:
            params['api_key'] = self.api_key
        
        try:
            print(f"Searching PubMed for: {search_query}")
            print(f"Search field: {search_field.value}")
            print(f"Sort by: {sort_by}")
            print(f"Search URL: {search_url}")
            print(f"Parameters: {params}")
            
            response = requests.get(search_url, params=params, timeout=30)
            
            # Debug response
            print(f"Response status: {response.status_code}")
            print(f"Response headers: {dict(response.headers)}")
            
            # Check if response is empty
            if not response.text.strip():
                print("Error: Empty response from PubMed API")
                return []
            
            # Check if response is HTML (error page)
            if response.text.strip().startswith('<'):
                print(f"Error: Received HTML instead of JSON. Response: {response.text[:500]}")
                # Check if it's a maintenance page
                if 'down_bethesda' in response.text or 'maintenance' in response.text.lower():
                    print("PubMed API appears to be temporarily unavailable for maintenance")
                    return []
                return []
            
            response.raise_for_status()
            
            try:
                data = response.json()
            except json.JSONDecodeError as json_error:
                print(f"JSON decode error: {json_error}")
                print(f"Response content: {response.text[:1000]}")
                return []
            
            pmids = data.get('esearchresult', {}).get('idlist', [])
            
            # Get search info
            search_info = data.get('esearchresult', {})
            total_count = search_info.get('count', 0)
            query_translation = search_info.get('querytranslation', '')
            
            print(f"Found {len(pmids)} PMIDs (total available: {total_count})")
            print(f"Query translation: {query_translation}")
            
            return pmids
            
        except requests.exceptions.RequestException as req_error:
            print(f"Request error searching PubMed: {req_error}")
            return []
        except Exception as e:
            print(f"Error searching PubMed: {e}")
            return []
    
    def fetch_documents(self, pmids: List[str]) -> List[ImprovedPubMedDocument]:
        """
        Fetch document details for given PMIDs with enhanced parsing.
        
        Args:
            pmids: List of PMIDs
            
        Returns:
            List of ImprovedPubMedDocument objects
        """
        if not pmids:
            return []
            
        documents = []
        batch_size = 20  # Process in batches to avoid overwhelming the API
        
        for i in range(0, len(pmids), batch_size):
            batch_pmids = pmids[i:i + batch_size]
            batch_docs = self._fetch_batch(batch_pmids)
            documents.extend(batch_docs)
            
            # Be nice to NCBI servers
            if i + batch_size < len(pmids):
                time.sleep(0.5)
        
        print(f"Successfully fetched {len(documents)} documents")
        return documents
    
    def _fetch_batch(self, pmids: List[str]) -> List[ImprovedPubMedDocument]:
        """Fetch a batch of documents with enhanced parsing."""
        fetch_url = f"{self.base_url}efetch.fcgi"
        params = {
            'db': 'pubmed',
            'id': ','.join(pmids),
            'retmode': 'xml',
            'email': self.email
        }
        
        if self.api_key:
            params['api_key'] = self.api_key
        
        try:
            response = requests.get(fetch_url, params=params, timeout=60)
            response.raise_for_status()
            
            return self._parse_xml_response(response.text)
            
        except Exception as e:
            print(f"Error fetching batch: {e}")
            return []
    
    def _parse_xml_response(self, xml_content: str) -> List[ImprovedPubMedDocument]:
        """Parse XML response and extract document information with enhanced parsing."""
        documents = []
        
        try:
            import xml.etree.ElementTree as ET
            root = ET.fromstring(xml_content)
            
            for article in root.findall('.//PubmedArticle'):
                try:
                    # Extract PMID
                    pmid_elem = article.find('.//PMID')
                    pmid = pmid_elem.text if pmid_elem is not None else ""
                    
                    # Extract title
                    title_elem = article.find('.//ArticleTitle')
                    title = title_elem.text if title_elem is not None else ""
                    
                    # Extract abstract (handle multiple AbstractText elements)
                    abstract_parts = []
                    for abstract_elem in article.findall('.//AbstractText'):
                        if abstract_elem.text:
                            abstract_parts.append(abstract_elem.text)
                    abstract = " ".join(abstract_parts)
                    
                    # Extract authors
                    authors = []
                    for author in article.findall('.//Author'):
                        lastname = author.find('.//LastName')
                        forename = author.find('.//ForeName')
                        if lastname is not None and forename is not None:
                            authors.append(f"{forename.text} {lastname.text}")
                    
                    # Extract journal
                    journal_elem = article.find('.//Journal/Title')
                    journal = journal_elem.text if journal_elem is not None else ""
                    
                    # Extract publication date
                    year_elem = article.find('.//PubDate/Year')
                    month_elem = article.find('.//PubDate/Month')
                    pub_date = ""
                    if year_elem is not None:
                        pub_date = year_elem.text
                        if month_elem is not None:
                            pub_date = f"{month_elem.text} {pub_date}"
                    
                    # Extract DOI
                    doi_elem = article.find('.//ELocationID[@EIdType="doi"]')
                    doi = doi_elem.text if doi_elem is not None else ""
                    
                    # Extract MeSH terms
                    mesh_terms = []
                    for mesh_elem in article.findall('.//MeshHeading/DescriptorName'):
                        if mesh_elem.text:
                            mesh_terms.append(mesh_elem.text)
                    
                    # Extract keywords
                    keywords = []
                    for keyword_elem in article.findall('.//Keyword'):
                        if keyword_elem.text:
                            keywords.append(keyword_elem.text)
                    
                    if pmid and (title or abstract):
                        doc = ImprovedPubMedDocument(
                            pmid=pmid,
                            title=title,
                            abstract=abstract,
                            authors=authors,
                            journal=journal,
                            publication_date=pub_date,
                            doi=doi,
                            mesh_terms=mesh_terms,
                            keywords=keywords
                        )
                        documents.append(doc)
                        
                except Exception as e:
                    print(f"Error parsing article: {e}")
                    continue
                    
        except Exception as e:
            print(f"Error parsing XML: {e}")
            
        return documents
    
    def fetch_document_by_pmid(self, pmid: str) -> ImprovedPubMedDocument:
        """
        Fetch a single document by PMID.
        
        Args:
            pmid: PubMed ID of the document to fetch
            
        Returns:
            ImprovedPubMedDocument object or None if not found
        """
        documents = self.fetch_documents([pmid])
        return documents[0] if documents else None
    
    def preview_documents(self, query: str, count: int = 10, 
                         search_field: SearchField = SearchField.TITLE_ABSTRACT,
                         date_range: str = None) -> List[ImprovedPubMedDocument]:
        """
        Preview PubMed documents - alias for search_and_fetch for compatibility.
        
        Args:
            query: Search query
            count: Number of results to return
            search_field: Which field to search in
            date_range: Date range in format "2023:2024"
            
        Returns:
            List of ImprovedPubMedDocument objects
        """
        return self.search_and_fetch(
            query=query,
            max_results=count,
            search_field=search_field,
            date_range=date_range
        )

    def search_and_fetch(self, query: str, max_results: int = 100, 
                        search_field: SearchField = SearchField.ALL_FIELDS,
                        date_range: str = None, sort_by: str = "relevance") -> List[ImprovedPubMedDocument]:
        """
        Search PubMed and fetch documents in one call with enhanced control.
        
        Args:
            query: Search query
            max_results: Maximum number of results
            search_field: Which field to search in
            date_range: Date range in format "2023:2024"
            sort_by: Sort order ("relevance", "date", "author", "journal")
            
        Returns:
            List of ImprovedPubMedDocument objects
        """
        pmids = self.search_pubmed(query, max_results, search_field, date_range, sort_by)
        return self.fetch_documents(pmids)
    
    def search_multiple_formats(self, query: str, max_results: int = 10, 
                              date_range: str = None) -> Dict[str, List[str]]:
        """
        Search PubMed using multiple query formats to compare results.
        
        Args:
            query: Base search query
            max_results: Maximum results per format
            date_range: Date range in format "2023:2024"
            
        Returns:
            Dictionary with results for each search format
        """
        results = {}
        
        search_formats = [
            ("All Fields", SearchField.ALL_FIELDS),
            ("Title/Abstract", SearchField.TITLE_ABSTRACT),
            ("Title Only", SearchField.TITLE),
            ("MeSH Terms", SearchField.MESH_TERMS)
        ]
        
        for format_name, search_field in search_formats:
            print(f"\nTesting {format_name} search...")
            pmids = self.search_pubmed(query, max_results, search_field, date_range)
            results[format_name] = pmids
            
        return results


def generate_enhanced_search_query_from_documents(uploaded_docs: List[Dict], 
                                                 search_field: SearchField = SearchField.TITLE_ABSTRACT) -> str:
    """
    Generate an enhanced PubMed search query based on uploaded documents.
    
    Args:
        uploaded_docs: List of uploaded document dictionaries
        search_field: Preferred search field
        
    Returns:
        Generated search query string
    """
    # Enhanced keyword extraction
    keywords = set()
    
    for doc in uploaded_docs:
        title = doc.get('title', '')
        content = doc.get('content', '')[:2000]  # First 2000 chars
        
        # Enhanced keyword extraction
        text = f"{title} {content}".lower()
        
        # Medical/scientific terms with weights
        medical_keywords = [
            'cancer', 'tumor', 'treatment', 'therapy', 'diagnosis', 
            'patient', 'clinical', 'study', 'trial', 'disease',
            'medicine', 'drug', 'intervention', 'outcome', 'mortality',
            'efficacy', 'safety', 'randomized', 'controlled', 'meta-analysis',
            'laryngeal', 'head', 'neck', 'squamous', 'carcinoma', 'oncology'
        ]
        
        for keyword in medical_keywords:
            if keyword in text:
                keywords.add(keyword)
    
    if keywords:
        # Create a more sophisticated search query
        top_keywords = sorted(keywords)[:3]  # Use top 3 keywords
        if search_field == SearchField.ALL_FIELDS:
            query = " OR ".join(top_keywords)
        else:
            field_suffix = f"[{search_field.value}]"
            query = " OR ".join([f"{kw}{field_suffix}" for kw in top_keywords])
    else:
        # Default fallback query
        if search_field == SearchField.ALL_FIELDS:
            query = "clinical trial OR treatment OR therapy"
        else:
            field_suffix = f"[{search_field.value}]"
            query = f"clinical trial{field_suffix} OR treatment{field_suffix} OR therapy{field_suffix}"
    
    return query


if __name__ == "__main__":
    # Test the improved PubMed retriever
    retriever = ImprovedPubMedRetriever()
    
    # Test different search formats
    print("🔬 Testing Improved PubMed Retriever")
    print("=" * 60)
    
    query = "Laryngeal Cancer"
    date_range = "2023:2024"
    
    # Test multiple search formats
    results = retriever.search_multiple_formats(query, max_results=5, date_range=date_range)
    
    print(f"\n📋 Comparison of search formats for '{query}' ({date_range}):")
    for format_name, pmids in results.items():
        print(f"{format_name}: {pmids[:3]} (total: {len(pmids)})")
    
    # Test enhanced search and fetch
    print(f"\n🔍 Testing enhanced search and fetch...")
    docs = retriever.search_and_fetch(
        query=query,
        max_results=3,
        search_field=SearchField.TITLE_ABSTRACT,
        date_range=date_range,
        sort_by="relevance"
    )
    
    for i, doc in enumerate(docs, 1):
        print(f"\n{i}. PMID: {doc.pmid}")
        print(f"   Title: {doc.title[:80]}...")
        print(f"   Journal: {doc.journal}")
        print(f"   Date: {doc.publication_date}")
        print(f"   MeSH Terms: {doc.mesh_terms[:3]}")
        print(f"   Keywords: {doc.keywords[:3]}") 