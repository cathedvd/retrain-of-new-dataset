# server.py - FIXED VERSION
from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import pandas as pd
import numpy as np
from feature_extractor import extract_features
import os
from dotenv import load_dotenv
import requests
import base64
import traceback
import logging

# ----------------------------
# Configure logging
# ----------------------------
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# ----------------------------
# Load environment variables
# ----------------------------
load_dotenv("bitly.env")
BITLY_TOKEN = os.getenv("BITLY_TOKEN")
load_dotenv("virustotal.env")
VT_API_KEY = os.getenv("VT_API_KEY")

app = Flask(__name__)
CORS(app)  # Enable CORS for cross-origin requests

# ----------------------------
# Load model, scaler, and label encoder
# ----------------------------
logger.info("Loading model artifacts...")

try:
    model = joblib.load("url_classifier_model.pkl")
    scaler = joblib.load("url_scaler.pkl")
    
    # Try to load label encoder (for multi-class models)
    try:
        label_encoder = joblib.load("label_encoder.pkl")
        logger.info(f"✓ Label encoder loaded: {label_encoder.classes_}")
    except FileNotFoundError:
        label_encoder = None
        logger.warning("⚠ No label encoder found - assuming binary classification")
    
    logger.info(f"✓ Model loaded: {type(model).__name__}")
    logger.info(f"✓ Model expects {model.n_features_in_} features")
    logger.info(f"✓ Model classes: {model.classes_}")
    
    # Get feature names from the training data
    # Import feature names from the extractor
    from feature_extractor import FEATURE_NAMES
    EXPECTED_FEATURES = FEATURE_NAMES
    NUM_EXPECTED = len(EXPECTED_FEATURES)
    
    logger.info(f"✓ Expected features: {NUM_EXPECTED}")
    
    # Verify feature count matches
    if model.n_features_in_ != NUM_EXPECTED:
        logger.error(f"❌ Feature mismatch! Model expects {model.n_features_in_}, extractor provides {NUM_EXPECTED}")
        logger.error("Please retrain the model with the correct feature extractor")
    
except Exception as e:
    logger.error(f"❌ Failed to load model: {e}")
    raise

logger.info("="*60)
logger.info("Server initialization complete!")
logger.info("="*60 + "\n")


# ----------------------------
# Helper Functions
# ----------------------------

def expand_bitly_url(url):
    """Expand Bitly shortened URLs."""
    import re
    
    if not BITLY_TOKEN:
        logger.warning("Bitly token not configured")
        return url
    
    if not any(domain in url for domain in ["bit.ly", "bitly.com"]):
        return url
    
    try:
        bitlink_id = re.sub(r"^https?://", "", url)
        headers = {
            "Authorization": f"Bearer {BITLY_TOKEN}",
            "Content-Type": "application/json"
        }
        response = requests.post(
            "https://api-ssl.bitly.com/v4/expand",
            headers=headers,
            json={"bitlink_id": bitlink_id},
            timeout=5
        )
        
        if response.status_code == 200:
            expanded = response.json().get("long_url", url)
            logger.info(f"Bitly expanded: {url} -> {expanded}")
            return expanded
        else:
            logger.warning(f"Bitly expand failed ({response.status_code}): {response.text}")
            
    except Exception as e:
        logger.warning(f"Bitly expand exception: {e}")
    
    return url


def check_virustotal(url):
    """Check URL against VirusTotal database."""
    if not VT_API_KEY:
        return {
            "vt_checked": False,
            "error": "VirusTotal API key not configured"
        }

    try:
        # Encode URL for VirusTotal API
        url_id = base64.urlsafe_b64encode(url.encode()).decode().strip("=")
        
        headers = {
            "x-apikey": VT_API_KEY
        }
        
        response = requests.get(
            f"https://www.virustotal.com/api/v3/urls/{url_id}",
            headers=headers,
            timeout=10
        )
        
        if response.status_code == 200:
            data = response.json()
            stats = data["data"]["attributes"]["last_analysis_stats"]
            
            result = {
                "vt_checked": True,
                "harmless": stats.get("harmless", 0),
                "malicious": stats.get("malicious", 0),
                "suspicious": stats.get("suspicious", 0),
                "undetected": stats.get("undetected", 0),
                "timeout": stats.get("timeout", 0)
            }
            
            total_detections = result["malicious"] + result["suspicious"]
            logger.info(f"VirusTotal: {total_detections} detections for {url}")
            
            return result
        
        elif response.status_code == 404:
            logger.info(f"VirusTotal: URL not found in database")
            return {
                "vt_checked": True,
                "not_found": True,
                "error": "URL not previously scanned"
            }
        
        else:
            logger.warning(f"VirusTotal API error ({response.status_code}): {response.text}")
            return {
                "vt_checked": False,
                "error": f"API error: {response.status_code}"
            }
    
    except Exception as e:
        logger.error(f"VirusTotal exception: {e}")
        return {
            "vt_checked": False,
            "error": str(e)
        }


def vt_has_match(vt_result, threshold=3):
    """Check if VirusTotal results exceed malicious threshold."""
    if not vt_result or not vt_result.get("vt_checked"):
        return False
    
    if vt_result.get("not_found"):
        return False
    
    malicious = vt_result.get("malicious", 0)
    suspicious = vt_result.get("suspicious", 0)
    
    total = malicious + suspicious
    return total >= threshold


def get_risk_level(phishing_probability):
    """Determine risk level based on phishing probability."""
    if phishing_probability >= 80:
        return "Very High Risk"
    elif phishing_probability >= 60:
        return "High Risk"
    elif phishing_probability >= 40:
        return "Medium Risk"
    elif phishing_probability >= 20:
        return "Low Risk"
    else:
        return "Very Low Risk"


def map_prediction_to_labels(probabilities, class_labels, label_encoder=None):
    """
    Map model predictions to human-readable labels.
    
    Handles both binary (-1, 1) and multi-class (benign, phishing, malware, etc.)
    """
    try:
        if label_encoder is not None:
            # Multi-class classification
            class_names = label_encoder.classes_
            
            # Look for benign and phishing classes
            benign_variants = ["benign", "safe", "legitimate"]
            phishing_variants = ["phishing", "malicious"]
            
            benign_idx = None
            phishing_idx = None
            
            for i, name in enumerate(class_names):
                name_lower = str(name).lower()
                if any(b in name_lower for b in benign_variants):
                    benign_idx = i
                elif any(p in name_lower for p in phishing_variants):
                    phishing_idx = i
            
            # If we can't find specific classes, use highest probability
            if benign_idx is None or phishing_idx is None:
                max_idx = np.argmax(probabilities)
                predicted_class = class_names[max_idx]
                confidence = probabilities[max_idx] * 100
                
                # Assume non-benign is suspicious
                is_safe = any(b in str(predicted_class).lower() for b in benign_variants)
                
                if is_safe:
                    return confidence, 100 - confidence
                else:
                    return 100 - confidence, confidence
            
            # Return benign and phishing probabilities
            prob_benign = probabilities[benign_idx] * 100
            prob_phishing = probabilities[phishing_idx] * 100
            
            return prob_benign, prob_phishing
        
        else:
            # Binary classification with numeric labels (-1, 1)
            if 1 in class_labels:
                benign_idx = list(class_labels).index(1)
                phishing_idx = list(class_labels).index(-1) if -1 in class_labels else (1 - benign_idx)
            else:
                # Assume first class is benign, second is phishing
                benign_idx = 0
                phishing_idx = 1
            
            prob_benign = probabilities[benign_idx] * 100
            prob_phishing = probabilities[phishing_idx] * 100
            
            return prob_benign, prob_phishing
    
    except Exception as e:
        logger.error(f"Error mapping predictions: {e}")
        # Fallback: assume first is benign, second is phishing
        return probabilities[0] * 100, probabilities[1] * 100


# ----------------------------
# Routes
# ----------------------------

@app.route("/", methods=["GET"])
def home():
    """Health check endpoint."""
    return jsonify({
        "status": "online",
        "service": "Phishing Detection API",
        "model": type(model).__name__,
        "features": NUM_EXPECTED,
        "endpoints": {
            "predict": "/predict (POST)",
            "health": "/health (GET)"
        }
    })


@app.route("/health", methods=["GET"])
def health():
    """Detailed health check."""
    return jsonify({
        "status": "healthy",
        "model_loaded": model is not None,
        "scaler_loaded": scaler is not None,
        "label_encoder_loaded": label_encoder is not None,
        "features_expected": NUM_EXPECTED,
        "model_classes": list(model.classes_) if hasattr(model, 'classes_') else None,
        "bitly_configured": BITLY_TOKEN is not None,
        "virustotal_configured": VT_API_KEY is not None
    })


@app.route("/predict", methods=["POST"])
def predict():
    """
    Predict if a URL is phishing or safe.
    
    Expected JSON: {"url": "https://example.com"}
    
    Returns: {
        "verdict": "Safe" or "Phishing",
        "phishing_probability": float,
        "safe_probability": float,
        "confidence": float,
        "risk_level": str,
        "original_url": str,
        "expanded_url": str or null,
        "virustotal": {...},
        "vt_override": bool
    }
    """
    try:
        # Parse request
        data = request.get_json(force=True)
        
        if "url" not in data or not data["url"]:
            logger.warning("Request missing 'url' field")
            return jsonify({"error": "Missing 'url' in request body"}), 400
        
        original_url = data["url"].strip()
        
        logger.info("="*80)
        logger.info(f"Processing URL: {original_url}")
        logger.info("="*80)
        
        # Step 1: Check VirusTotal BEFORE expansion
        vt_original = check_virustotal(original_url)
        
        # Step 2: Expand shortened URLs
        expanded_url = expand_bitly_url(original_url)
        
        # Step 3: Check VirusTotal AFTER expansion (if URL changed)
        vt_expanded = None
        if expanded_url != original_url:
            vt_expanded = check_virustotal(expanded_url)
        
        # Step 4: Check VirusTotal override
        vt_flag = False
        prob_benign = None
        prob_phishing = None
        confidence = None
        
        if vt_has_match(vt_original) or vt_has_match(vt_expanded):
            logger.warning("⚠️ VirusTotal flagged URL as malicious")
            vt_flag = True
            prob_benign = 0.0
            prob_phishing = 100.0
            confidence = 100.0
        
        else:
            # Step 5: Extract features
            logger.info("Extracting features...")
            features_dict = extract_features(expanded_url)
            
            if len(features_dict) != NUM_EXPECTED:
                logger.error(f"Feature count mismatch! Got {len(features_dict)}, expected {NUM_EXPECTED}")
                return jsonify({
                    "error": f"Feature extraction failed: expected {NUM_EXPECTED} features, got {len(features_dict)}"
                }), 500
            
            # Verify all features are present
            missing_features = set(EXPECTED_FEATURES) - set(features_dict.keys())
            if missing_features:
                logger.error(f"Missing features: {missing_features}")
                return jsonify({"error": f"Missing features: {missing_features}"}), 500
            
            # Step 6: Order features correctly
            ordered_features = [features_dict[fname] for fname in EXPECTED_FEATURES]
            
            # Log feature sample for debugging
            logger.info(f"Features extracted: {len(ordered_features)}")
            logger.info(f"Sample features (first 10): {dict(list(features_dict.items())[:10])}")
            
            # Step 7: Create DataFrame
            df_features = pd.DataFrame([ordered_features], columns=EXPECTED_FEATURES)
            
            # Step 8: Scale features
            logger.info("Scaling features...")
            features_scaled = scaler.transform(df_features)
            
            # Check scaled feature variance
            feature_std = np.std(features_scaled)
            if feature_std < 0.01:
                logger.warning(f"⚠️ Low feature variance after scaling: {feature_std:.6f}")
            
            logger.info(f"Scaled features - min: {features_scaled.min():.4f}, max: {features_scaled.max():.4f}, std: {feature_std:.4f}")
            
            # Step 9: Make prediction
            logger.info("Making prediction...")
            probabilities = model.predict_proba(features_scaled)[0]
            prediction = model.predict(features_scaled)[0]
            
            logger.info(f"Raw prediction: {prediction}")
            logger.info(f"Class probabilities: {probabilities}")
            
            # Step 10: Map to benign/phishing probabilities
            prob_benign, prob_phishing = map_prediction_to_labels(
                probabilities, 
                model.classes_,
                label_encoder
            )
            
            prob_benign = round(prob_benign, 2)
            prob_phishing = round(prob_phishing, 2)
            confidence = round(max(probabilities) * 100, 2)
            
            logger.info(f"Mapped probabilities - Safe: {prob_benign}%, Phishing: {prob_phishing}%")
        
        # Step 11: Determine verdict and risk level
        verdict = "Phishing" if prob_phishing >= 50 else "Safe"
        risk_level = get_risk_level(prob_phishing)
        
        logger.info(f"Final verdict: {verdict} ({risk_level})")
        logger.info("="*80 + "\n")
        
        # Step 12: Build response
        response = {
            "verdict": verdict,
            "phishing_probability": prob_phishing,
            "safe_probability": prob_benign,
            "confidence": confidence,
            "risk_level": risk_level,
            "original_url": original_url,
            "expanded_url": expanded_url if expanded_url != original_url else None,
            "vt_override": vt_flag,
            "virustotal": {
                "original": vt_original,
                "expanded": vt_expanded
            }
        }
        
        return jsonify(response), 200
    
    except Exception as e:
        logger.error(f"❌ Error in /predict: {e}")
        logger.error(traceback.format_exc())
        
        return jsonify({
            "error": "Internal server error",
            "message": str(e),
            "type": type(e).__name__
        }), 500


@app.errorhandler(404)
def not_found(e):
    return jsonify({
        "error": "Endpoint not found",
        "message": "Please use /predict (POST) for predictions or / (GET) for status"
    }), 404


@app.errorhandler(500)
def internal_error(e):
    return jsonify({
        "error": "Internal server error",
        "message": str(e)
    }), 500


# ----------------------------
# Main
# ----------------------------
if __name__ == "__main__":
    logger.info("\n" + "="*60)
    logger.info("Starting Phishing Detection Server")
    logger.info("="*60)
    logger.info(f"Model: {type(model).__name__}")
    logger.info(f"Features: {NUM_EXPECTED}")
    logger.info(f"Classes: {model.classes_}")
    logger.info(f"Bitly: {'Configured' if BITLY_TOKEN else 'Not configured'}")
    logger.info(f"VirusTotal: {'Configured' if VT_API_KEY else 'Not configured'}")
    logger.info("="*60 + "\n")
    
    # Run server
    app.run(
        host="0.0.0.0",
        port=5000,
        debug=True  # Set to False in production
    )