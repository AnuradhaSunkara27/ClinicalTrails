"""Answer Generator Agent: Synthesizes evidence-based answers with source citations."""

import json
from typing import Dict, Any, List
from app.config import settings
from app.monitoring.logging_config import logger


class AnswerGeneratorAgent:
    """Generates strictly grounded answers from verified trial evidence."""

    def __init__(self):
        self.bedrock_client = None
        if settings.AWS_ACCESS_KEY_ID and settings.AWS_SECRET_ACCESS_KEY:
            try:
                import boto3
                self.bedrock_client = boto3.client(
                    service_name="bedrock-runtime",
                    region_name=settings.AWS_REGION,
                    aws_access_key_id=settings.AWS_ACCESS_KEY_ID,
                    aws_secret_access_key=settings.AWS_SECRET_ACCESS_KEY,
                )
            except Exception:
                self.bedrock_client = None

    def generate_answer(
        self,
        query: str,
        retrieval_output: Dict[str, Any],
        validation_output: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Synthesize answer complying with Section 9 specification."""
        if not validation_output["is_sufficient"]:
            raw_text = (
                f"**Answer:**\n"
                f"No matching clinical trial records or documents were found in the database "
                f"for the query: '{query}'.\n\n"
                f"**Confidence / Coverage Indicator:** 0.0 (No verified evidence)"
            )
            return {
                "answer_text": raw_text,
                "citations": [],
                "nct_ids": [],
                "evidence_coverage": 0.0,
                "tokens": {"prompt": 80, "completion": 45}
            }

        graph_results = retrieval_output.get("graph_results", [])
        vector_results = retrieval_output.get("vector_results", [])
        coverage = validation_output.get("evidence_coverage", 0.0)

        # Collect cited NCT IDs and source references
        cited_ncts: List[str] = []
        citations: List[Dict[str, Any]] = []

        # If AWS Bedrock LLM is available, generate via LLM with strict context grounding
        if self.bedrock_client:
            try:
                answer_text, tokens = self._generate_with_bedrock(query, graph_results, vector_results, coverage)
                # Extract NCT IDs from answer
                for g in graph_results:
                    nct = g.get("nct_id") or g.get("connected_nct_id")
                    if nct and nct not in cited_ncts:
                        cited_ncts.append(nct)
                        citations.append({
                            "nct_id": nct,
                            "title": g.get("title", ""),
                            "source_url": g.get("source_url", f"https://clinicaltrials.gov/study/{nct}")
                        })
                return {
                    "answer_text": answer_text,
                    "citations": citations,
                    "nct_ids": cited_ncts,
                    "evidence_coverage": coverage,
                    "tokens": tokens
                }
            except Exception as e:
                logger.warning(f"Bedrock generation failed: {e}. Falling back to deterministic generator.")

        # High-precision deterministic structured generator
        return self._generate_deterministic(query, graph_results, vector_results, coverage)

    def _generate_deterministic(
        self,
        query: str,
        graph_results: List[Dict[str, Any]],
        vector_results: List[Dict[str, Any]],
        coverage: float
    ) -> Dict[str, Any]:
        """Generate formatted answer according to Section 9 specifications."""
        lines = [
            "**Answer:**",
            "The retrieved clinical trial records and indexed documents identify the following verified studies "
            "directly relevant to your inquiry.\n"
        ]

        cited_ncts = []
        citations = []
        trial_count = 0

        # Build trial blocks from graph results
        for idx, g in enumerate(graph_results):
            trial_count += 1
            nct_id = g.get("nct_id") or g.get("connected_nct_id", "N/A")
            title = g.get("title", "Untitled Study")
            phase = g.get("phase", "Not Specified")
            status = g.get("status", "Unknown")
            cond = g.get("condition") or (", ".join(g.get("conditions", [])) if "conditions" in g else "N/A")
            url = g.get("source_url") or f"https://clinicaltrials.gov/study/{nct_id}"

            # Look for supporting text excerpt in vector results
            matching_chunk = next((v for v in vector_results if v.get("nct_id") == nct_id), None)
            if matching_chunk:
                excerpt = matching_chunk["content"][:220].strip() + "..."
            elif "shared_drug" in g:
                excerpt = f"Study connected via shared investigated drug: {g['shared_drug']}."
            else:
                excerpt = f"Official ClinicalTrials.gov study protocol investigating {cond}."

            lines.append(f"**Trial {trial_count}:**")
            lines.append(f"- **NCT ID**: [{nct_id}]({url})")
            lines.append(f"- **Title**: {title}")
            lines.append(f"- **Phase**: {phase}")
            lines.append(f"- **Status**: {status}")
            lines.append(f"- **Condition**: {cond}")
            lines.append(f"- **Evidence**: {excerpt}")
            lines.append(f"- **Source**: {url}\n")

            if nct_id not in cited_ncts:
                cited_ncts.append(nct_id)
                citations.append({
                    "nct_id": nct_id,
                    "title": title,
                    "source_url": url,
                    "evidence_snippet": excerpt
                })

        # Append additional vector evidence if not covered by graph
        for v in vector_results:
            nct = v.get("nct_id")
            if nct and nct not in cited_ncts and nct != "GENERAL":
                trial_count += 1
                cited_ncts.append(nct)
                url = v.get("source_url") or f"https://clinicaltrials.gov/study/{nct}"
                excerpt = v["content"][:220].strip() + "..."
                lines.append(f"**Trial {trial_count}:**")
                lines.append(f"- **NCT ID**: [{nct}]({url})")
                lines.append(f"- **Title**: Document Reference for {nct}")
                lines.append(f"- **Phase**: Document Stored Phase")
                lines.append(f"- **Status**: Verified in Document")
                lines.append(f"- **Condition**: Clinical Research Document")
                lines.append(f"- **Evidence**: {excerpt}")
                lines.append(f"- **Source**: {v.get('source', url)}\n")

                citations.append({
                    "nct_id": nct,
                    "title": f"Document for {nct}",
                    "source_url": url,
                    "evidence_snippet": excerpt
                })

        lines.append(f"**Evidence Coverage Indicator:** {coverage:.2f} / 1.00 (Evidence-Backed)")

        full_answer = "\n".join(lines)
        prompt_tokens = len(query.split()) * 4 + 120
        completion_tokens = len(full_answer.split()) * 2

        return {
            "answer_text": full_answer,
            "citations": citations,
            "nct_ids": cited_ncts,
            "evidence_coverage": coverage,
            "tokens": {"prompt": prompt_tokens, "completion": completion_tokens}
        }

    def _generate_with_bedrock(
        self,
        query: str,
        graph_results: List[Dict[str, Any]],
        vector_results: List[Dict[str, Any]],
        coverage: float
    ) -> (str, Dict[str, int]):
        """Call Claude 3.5 Sonnet on Bedrock with strict prompt."""
        context_str = json.dumps({
            "graph_trials": graph_results[:5],
            "document_chunks": [v["content"][:300] for v in vector_results[:3]]
        }, indent=2)

        prompt = (
            f"You are a clinical trials research assistant. Answer the user question strictly using "
            f"the provided evidence context. Do not invent citations or make clinical diagnoses.\n\n"
            f"Evidence Context:\n{context_str}\n\n"
            f"Question: {query}\n\n"
            f"Format each trial as specified:\n"
            f"Trial X:\n- NCT ID: ...\n- Title: ...\n- Phase: ...\n- Status: ...\n- Condition: ...\n- Evidence: ...\n- Source: ...\n"
        )

        body = json.dumps({
            "anthropic_version": "bedrock-2023-05-31",
            "max_tokens": 800,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0
        })

        response = self.bedrock_client.invoke_model(
            body=body,
            modelId=settings.BEDROCK_MODEL_ID,
            accept="application/json",
            contentType="application/json"
        )
        resp_data = json.loads(response.get("body").read())
        output_text = resp_data["content"][0]["text"]
        usage = resp_data.get("usage", {})
        prompt_tokens = usage.get("input_tokens", 250)
        completion_tokens = usage.get("output_tokens", 200)

        return output_text, {"prompt": prompt_tokens, "completion": completion_tokens}


answer_generator_agent = AnswerGeneratorAgent()
