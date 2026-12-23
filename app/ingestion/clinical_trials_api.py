"""Client for official ClinicalTrials.gov REST API v2."""

import json
import time
from typing import List, Dict, Any, Optional
import requests
from app.config import settings
from app.monitoring.logging_config import logger


class ClinicalTrialsAPIClient:
    """Client for retrieving and parsing real studies from ClinicalTrials.gov API v2."""

    def __init__(self, base_url: Optional[str] = None):
        self.base_url = base_url or settings.CLINICAL_TRIALS_API_BASE
        self.session = requests.Session()
        self.session.headers.update({
            "Accept": "application/json",
            "User-Agent": "ClinicalTrialsKnowledgeBase/1.0"
        })

    def fetch_studies(
        self,
        page_size: int = 50,
        max_records: int = 100,
        query_condition: Optional[str] = None,
        query_term: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Fetch raw study records from ClinicalTrials.gov with pagination and retries."""
        endpoint = f"{self.base_url}/studies"
        all_studies: List[Dict[str, Any]] = []
        next_page_token: Optional[str] = None

        logger.info(
            f"Fetching up to {max_records} trials from ClinicalTrials.gov API "
            f"(page_size={page_size}, condition={query_condition}, term={query_term})"
        )

        while len(all_studies) < max_records:
            params: Dict[str, Any] = {
                "pageSize": min(page_size, max_records - len(all_studies)),
                "format": "json"
            }
            if query_condition:
                params["query.cond"] = query_condition
            if query_term:
                params["query.term"] = query_term
            if next_page_token:
                params["pageToken"] = next_page_token

            retries = 3
            success = False
            for attempt in range(1, retries + 1):
                try:
                    logger.debug(f"Requesting {endpoint} with params={params} (attempt {attempt})")
                    resp = self.session.get(endpoint, params=params, timeout=15)
                    if resp.status_code == 200:
                        data = resp.json()
                        studies = data.get("studies", [])
                        all_studies.extend(studies)
                        next_page_token = data.get("nextPageToken")
                        success = True
                        logger.info(f"Retrieved {len(studies)} studies. Cumulative total: {len(all_studies)}")
                        break
                    else:
                        logger.warning(
                            f"ClinicalTrials API returned HTTP {resp.status_code}: {resp.text[:200]}"
                        )
                except Exception as e:
                    logger.warning(f"Error fetching from ClinicalTrials API (attempt {attempt}/{retries}): {e}")
                time.sleep(1.5 * attempt)

            if not success:
                logger.error("Failed to retrieve batch from ClinicalTrials.gov API after retries.")
                break

            if not next_page_token or len(all_studies) >= max_records:
                break

        return all_studies

    def normalize_study(self, raw_study: Dict[str, Any]) -> Dict[str, Any]:
        """Normalize a ClinicalTrials.gov v2 protocolSection into structured record."""
        protocol = raw_study.get("protocolSection", {})
        
        # 1. NCT & Titles
        id_mod = protocol.get("identificationModule", {})
        nct_id = id_mod.get("nctId", "UNKNOWN")
        brief_title = id_mod.get("briefTitle", "")
        official_title = id_mod.get("officialTitle", brief_title)
        
        # 2. Status & Dates
        status_mod = protocol.get("statusModule", {})
        overall_status = status_mod.get("overallStatus", "UNKNOWN")
        start_date = status_mod.get("startDateStruct", {}).get("date", "Not Provided")
        completion_date = status_mod.get("completionDateStruct", {}).get("date", "Not Provided")

        # 3. Phases
        design_mod = protocol.get("designModule", {})
        phases_list = design_mod.get("phases", [])
        phase = ", ".join(phases_list) if phases_list else "Not Applicable"

        # 4. Conditions
        cond_mod = protocol.get("conditionsModule", {})
        conditions = cond_mod.get("conditions", [])

        # 5. Interventions & Drugs
        arms_mod = protocol.get("armsInterventionsModule", {})
        interventions_raw = arms_mod.get("interventions", [])
        interventions = []
        drugs = []
        for item in interventions_raw:
            itype = item.get("type", "OTHER")
            iname = item.get("name", "").strip()
            idesc = item.get("description", "")
            if iname:
                interventions.append(iname)
                if itype in ["DRUG", "BIOLOGICAL", "GENETIC"]:
                    drugs.append(iname)

        # 6. Sponsors
        spon_mod = protocol.get("sponsorCollaboratorsModule", {})
        lead_sponsor = spon_mod.get("leadSponsor", {}).get("name", "Unknown Sponsor")
        collaborators = [c.get("name") for c in spon_mod.get("collaborators", []) if c.get("name")]
        sponsors = [lead_sponsor] + collaborators

        # 7. Descriptions
        desc_mod = protocol.get("descriptionModule", {})
        brief_summary = desc_mod.get("briefSummary", "")
        detailed_description = desc_mod.get("detailedDescription", "")
        full_description = f"{brief_summary}\n\n{detailed_description}".strip()

        # 8. Eligibility
        elig_mod = protocol.get("eligibilityModule", {})
        criteria = elig_mod.get("eligibilityCriteria", "Not specified")
        gender = elig_mod.get("sex", "ALL")
        min_age = elig_mod.get("minimumAge", "N/A")
        max_age = elig_mod.get("maximumAge", "N/A")

        # 9. Locations
        loc_mod = protocol.get("contactsLocationsModule", {})
        locations = []
        for loc in loc_mod.get("locations", []):
            facility = loc.get("facility", "")
            city = loc.get("city", "")
            state = loc.get("state", "")
            country = loc.get("country", "")
            loc_str = ", ".join(filter(None, [facility, city, state, country]))
            if loc_str:
                locations.append(loc_str)

        source_url = f"https://clinicaltrials.gov/study/{nct_id}"

        return {
            "nct_id": nct_id,
            "title": brief_title or official_title,
            "official_title": official_title,
            "status": overall_status,
            "phase": phase,
            "conditions": conditions,
            "interventions": interventions,
            "drugs": drugs,
            "sponsors": sponsors,
            "lead_sponsor": lead_sponsor,
            "study_design": design_mod.get("designInfo", {}).get("allocation", "Not specified"),
            "eligibility_criteria": criteria,
            "gender": gender,
            "min_age": min_age,
            "max_age": max_age,
            "description": full_description or brief_summary,
            "locations": locations[:15], # top 15 locations
            "start_date": start_date,
            "completion_date": completion_date,
            "source_url": source_url
        }

    def save_raw_batch(self, raw_studies: List[Dict[str, Any]], filename: Optional[str] = None) -> str:
        """Save raw API response to data/raw/ directory."""
        if not filename:
            filename = f"trials_raw_{int(time.time())}.json"
        filepath = settings.RAW_DATA_DIR / filename
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(raw_studies, f, indent=2)
        logger.info(f"Saved {len(raw_studies)} raw trial records to {filepath}")
        return str(filepath)

    def save_normalized_records(self, normalized_records: List[Dict[str, Any]]) -> str:
        """Save/merge normalized records to data/processed/trials.json incrementally."""
        target_file = settings.PROCESSED_DATA_DIR / "trials.json"
        existing: Dict[str, Dict[str, Any]] = {}
        if target_file.exists():
            try:
                with open(target_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    for item in data:
                        existing[item["nct_id"]] = item
            except Exception as e:
                logger.warning(f"Could not read existing processed trials: {e}")

        new_count = 0
        for record in normalized_records:
            if record["nct_id"] not in existing:
                new_count += 1
            existing[record["nct_id"]] = record

        all_records = list(existing.values())
        with open(target_file, "w", encoding="utf-8") as f:
            json.dump(all_records, f, indent=2)

        logger.info(
            f"Successfully stored {len(all_records)} normalized trials in {target_file} "
            f"({new_count} new additions)."
        )
        return str(target_file)
