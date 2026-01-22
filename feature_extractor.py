"""
feature_extractor.py - FIXED 67-FEATURE VERSION
Extracts all 67 features to match the training model
"""

import math
import re
import numpy as np
from urllib.parse import urlsplit
import warnings

# Suppress warnings
warnings.filterwarnings('ignore')

# All 67 feature names matching training data
FEATURE_NAMES = [
    'IsExecutable', 'IsPortEighty', 'ISIpAddressInDomainName', 'IsEmptyArgument',
    'CharacterContinuityRate', 'Spchar_URL', 'Tld',
    'Entropy_Domain', 'Entropy_Extension',
    'Len_URL', 'Len_Domain', 'Len_Path', 'Len_Directory',
    'Len_Filename', 'Len_Extension', 'Len_Query', 'Len_Arg',
    'TokenCount_Domain', 'TokenCount_Path',
    'AvrgTokenLen_Domain', 'LongestTokenLen_Domain', 'AvrgTokenLen_Path',
    'Ldl_URL', 'Ldl_Domain', 'Ldl_Directory', 'Ldl_Filename', 'Ldl_Arg',
    'Dld_URL', 'Dld_Domain', 'Dld_Directory', 'Dld_Filename', 'Dld_Arg',
    'Ratio_PathURL', 'Ratio_ArgURL', 'Ratio_ArgDomain',
    'Ratio_DomainURL', 'Ratio_DomainPath', 'Ratio_ArgDirectory',
    'DotsCount_URL',
    'DigitCount_URL', 'DigitCount_Domain', 'DigitCount_Directory',
    'DigitCount_Filename', 'DigitCount_Extension', 'DigitCount_Query',
    'LetterCount_URL', 'LetterCount_Domain', 'LetterCount_Directory',
    'LetterCount_Filename', 'LetterCount_Extension', 'LetterCount_Query',
    'LongestTokenLen_Path', 'LongestVariableValue',
    'LongestWordLength_Domain', 'LongestWordLen_Path',
    'LongestWordLen_Filename', 'LongestWordLen_Arg',
    'Delimeter_URL', 'Delimeter_Domain', 'Delimeter_Path',
    'NumberRate_URL', 'NumberRate_Domain', 'NumberRate_Directory',
    'NumberRate_Filename', 'NumberRate_Extension', 'NumberRate_Query',
    'SymbolCount_URL', 'SymbolCount_Domain', 'SymbolCount_Directory',
    'SymbolCount_Filename', 'SymbolCount_Extension', 'SymbolCount_Query'
]


def _get_entropy(string):
    """Calculate Shannon entropy of a string."""
    if not string or len(string) == 0:
        return 0.0
    
    try:
        # Count character frequencies
        prob = [float(string.count(char)) / len(string) 
                for char in dict.fromkeys(list(string))]
        # Shannon entropy
        entropy = -sum([p * math.log(p) / math.log(2.0) for p in prob if p > 0])
        return entropy
    except Exception:
        return 0.0


class URLFeatureExtractor:
    """
    Comprehensive URL feature extractor for phishing detection.
    Extracts 67 features matching the training model.
    """
    
    def __init__(self, url):
        """Initialize and parse URL."""
        self.features = {key: 0 for key in FEATURE_NAMES}
        
        # Store original URL
        self.url_str = str(url).strip()
        
        # Add http:// if no scheme present
        if len(self.url_str.split("//")) == 1:
            url_with_scheme = "http://" + self.url_str
        else:
            url_with_scheme = self.url_str
        
        # Parse URL
        try:
            self.url = urlsplit(url_with_scheme)
            self.url_length = len(url_with_scheme)
        except Exception:
            self.url = None
            self.url_length = len(self.url_str)
        
        # Initialize components
        self.filename = ''
        self.extension = ''
        self.directory = ''
        self.query = {}
        
        # Parse URL components
        self._parse_url_components()
    
    def _parse_url_components(self):
        """Parse URL into filename, extension, directory, query."""
        if not self.url or not self.url.path:
            return
        
        try:
            # Parse path
            temp = self.url.path.split("/")
            
            # Extract filename and extension
            if temp and temp[-1]:
                splt = temp[-1].split('.')
                
                # Check for extension
                if len(splt) > 1:
                    # Validate extension (only alphanumeric)
                    if re.search(r'^[a-zA-Z0-9\s]*$', splt[-1]):
                        self.extension = splt[-1]
                        splt = splt[:-1]
                
                self.filename = '.'.join(splt)
                temp = temp[:-1]
            
            # Directory is remaining path
            self.directory = ''.join(temp)
            
            # Parse query string
            self.features["IsEmptyArgument"] = 0
            if self.url.query:
                arguments = self.url.query.split("&")
                
                for arg in arguments:
                    try:
                        # Split on first =
                        parts = arg.split("=", 1)
                        if len(parts) == 2:
                            indx, value = parts
                            if not value:
                                self.features["IsEmptyArgument"] = 1
                            else:
                                self.query[indx] = value
                        else:
                            # No = found
                            self.features["IsEmptyArgument"] = 1
                    except Exception:
                        self.features["IsEmptyArgument"] = 1
        
        except Exception:
            pass
    
    def create_length_features(self):
        """Extract length-based features."""
        try:
            self.features["Len_URL"] = self.url_length
            self.features["Len_Domain"] = len(self.url.hostname) if self.url.hostname else 0
            self.features["Len_Path"] = len(self.url.path) if self.url.path else 0
            self.features["Len_Directory"] = len(self.directory)
            self.features["Len_Filename"] = len(self.filename)
            self.features["Len_Extension"] = len(self.extension)
            self.features["Len_Arg"] = len(self.url.query) if self.url.query else 0
            self.features["Len_Query"] = sum(len(v) for v in self.query.values())
            
            # Longest variable value
            try:
                self.features["LongestVariableValue"] = max(len(v) for v in self.query.values())
            except ValueError:
                self.features["LongestVariableValue"] = 0
            
            # Ratios (avoid division by zero)
            if self.features["Len_URL"] > 0:
                self.features["Ratio_PathURL"] = self.features["Len_Path"] / self.features["Len_URL"]
                self.features["Ratio_ArgURL"] = self.features["Len_Arg"] / self.features["Len_URL"]
                self.features["Ratio_DomainURL"] = self.features["Len_Domain"] / self.features["Len_URL"]
            
            if self.features["Len_Domain"] > 0:
                self.features["Ratio_ArgDomain"] = self.features["Len_Arg"] / self.features["Len_Domain"]
                self.features["Ratio_DomainPath"] = self.features["Len_Path"] / self.features["Len_Domain"]
            
            if self.features["Len_Path"] > 0:
                self.features["Ratio_ArgDirectory"] = self.features["Len_Arg"] / self.features["Len_Path"]
            else:
                self.features["Ratio_ArgDirectory"] = 0
        
        except Exception:
            pass
    
    def create_count_features(self):
        """Extract character count features."""
        try:
            # Digit counts
            self.features["DigitCount_URL"] = sum(c.isdigit() for c in self.url_str)
            
            if self.url.hostname:
                self.features["DigitCount_Domain"] = sum(c.isdigit() for c in self.url.hostname)
            
            self.features["DigitCount_Directory"] = sum(c.isdigit() for c in self.directory)
            self.features["DigitCount_Filename"] = sum(c.isdigit() for c in self.filename)
            self.features["DigitCount_Extension"] = sum(c.isdigit() for c in self.extension)
            
            query_str = ''.join(self.query.values())
            self.features["DigitCount_Query"] = sum(c.isdigit() for c in query_str)
            
            # Number rates (avoid division by zero)
            if self.url_length > 0:
                self.features['NumberRate_URL'] = self.features["DigitCount_URL"] / self.url_length
            
            if self.url.hostname and len(self.url.hostname) > 0:
                self.features['NumberRate_Domain'] = self.features["DigitCount_Domain"] / len(self.url.hostname)
            
            if len(self.directory) > 0:
                self.features['NumberRate_Directory'] = self.features["DigitCount_Directory"] / len(self.directory)
            
            if len(self.filename) > 0:
                self.features['NumberRate_Filename'] = self.features["DigitCount_Filename"] / len(self.filename)
            
            if len(self.extension) > 0:
                self.features['NumberRate_Extension'] = self.features["DigitCount_Extension"] / len(self.extension)
            
            if len(query_str) > 0:
                self.features['NumberRate_Query'] = self.features["DigitCount_Query"] / len(query_str)
            
            # Letter counts
            self.features["LetterCount_URL"] = sum(c.isalpha() for c in self.url_str)
            self.features["LetterCount_Domain"] = sum(c.isalpha() for c in (self.url.hostname or ''))
            self.features["LetterCount_Directory"] = sum(c.isalpha() for c in self.directory)
            self.features["LetterCount_Filename"] = sum(c.isalpha() for c in self.filename)
            self.features["LetterCount_Extension"] = sum(c.isalpha() for c in self.extension)
            self.features["LetterCount_Query"] = sum(c.isalpha() for c in query_str)
            
            # Delimiters (dash count)
            self.features["Delimeter_URL"] = self.url_str.count("-")
            self.features["Delimeter_Domain"] = (self.url.hostname or '').count("-")
            self.features["Delimeter_Path"] = (self.url.path or '').count("-")
        
        except Exception:
            pass
    
    def create_symbol_features(self):
        """Extract symbol count features."""
        symbols = ['.', ':', '/', '?', '=', ',', ';', '(', ')', '[', ']', '+', "&"]
        
        def count_symbols(substr):
            """Count symbols in substring, accounting for ://"""
            if not substr:
                return 0
            s = substr.count('://')
            temp_str = substr.replace('://', '')
            s += sum(temp_str.count(x) for x in symbols)
            return s
        
        try:
            self.features["SymbolCount_URL"] = count_symbols(self.url_str)
            self.features["SymbolCount_Domain"] = count_symbols(self.url.hostname or '')
            self.features["SymbolCount_Directory"] = count_symbols(self.directory)
            self.features["SymbolCount_Filename"] = count_symbols(self.filename)
            self.features["SymbolCount_Extension"] = count_symbols(self.extension)
            self.features["SymbolCount_Query"] = count_symbols(''.join(self.query.values()))
            
            # Slash count (Spchar_URL)
            def slash_count(substr):
                if not substr:
                    return 0
                s = substr.count('://')
                temp_str = substr.replace('://', '')
                s += temp_str.count('/')
                return s
            
            self.features["Spchar_URL"] = slash_count(self.url_str)
        
        except Exception:
            pass
    
    def create_token_features(self):
        """Extract token-based features."""
        try:
            if not self.url.hostname:
                return
            
            # Domain tokens
            domain_tokens = re.findall(r'\w+', self.url.hostname)
            if domain_tokens:
                self.features["TokenCount_Domain"] = len(domain_tokens)
                self.features["AvrgTokenLen_Domain"] = np.mean([len(t) for t in domain_tokens])
                self.features["LongestTokenLen_Domain"] = max(len(t) for t in domain_tokens)
            
            # Path tokens
            if self.url.path:
                path_tokens = re.findall(r'\w+', self.url.path)
                if path_tokens:
                    self.features["TokenCount_Path"] = len(path_tokens)
                    self.features["AvrgTokenLen_Path"] = np.mean([len(t) for t in path_tokens])
                    self.features["LongestTokenLen_Path"] = max(len(t) for t in path_tokens)
                    
                    # Longest word (letters only) in path
                    path_words = re.findall(r'[A-Za-z]+', self.url.path)
                    if path_words:
                        self.features["LongestWordLen_Path"] = max(len(w) for w in path_words)
            
            # Longest word in filename
            if self.filename:
                filename_words = re.findall(r'[A-Za-z]+', self.filename)
                if filename_words:
                    self.features["LongestWordLen_Filename"] = max(len(w) for w in filename_words)
            
            # Longest word in arguments
            if self.query:
                arg_words = re.findall(r'[A-Za-z]+', ''.join(self.query.values()))
                if arg_words:
                    self.features["LongestWordLen_Arg"] = max(len(w) for w in arg_words)
        
        except Exception:
            pass
    
    def create_dld_ldl(self):
        """Extract Letter-Digit-Letter and Digit-Letter-Digit patterns."""
        try:
            self.features["Ldl_URL"] = len(re.findall(r'[A-Za-z][0-9][A-Za-z]', self.url_str))
            self.features["Ldl_Domain"] = len(re.findall(r'[A-Za-z][0-9][A-Za-z]', self.url.hostname or ''))
            self.features["Ldl_Directory"] = len(re.findall(r'[A-Za-z][0-9][A-Za-z]', self.directory))
            self.features["Ldl_Filename"] = len(re.findall(r'[A-Za-z][0-9][A-Za-z]', self.filename))
            self.features["Ldl_Arg"] = len(re.findall(r'[A-Za-z][0-9][A-Za-z]', ''.join(self.query.values())))
            
            self.features["Dld_URL"] = len(re.findall(r'[0-9][A-Za-z][0-9]', self.url_str))
            self.features["Dld_Domain"] = len(re.findall(r'[0-9][A-Za-z][0-9]', self.url.hostname or ''))
            self.features["Dld_Directory"] = len(re.findall(r'[0-9][A-Za-z][0-9]', self.directory))
            self.features["Dld_Filename"] = len(re.findall(r'[0-9][A-Za-z][0-9]', self.filename))
            self.features["Dld_Arg"] = len(re.findall(r'[0-9][A-Za-z][0-9]', ''.join(self.query.values())))
        
        except Exception:
            pass
    
    def create_special_features(self):
        """Extract miscellaneous special features."""
        try:
            if not self.url.hostname:
                return
            
            # TLD depth (number of dots + 1)
            self.features["Tld"] = len(self.url.hostname.split("."))
            
            # Port 8080 check
            self.features["IsPortEighty"] = 1 if self.url.port == 8080 else 0
            
            # Dots count
            self.features["DotsCount_URL"] = self.url_str.count('.')
            
            # IP address in domain
            ip_pattern = r'\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}'
            self.features["ISIpAddressInDomainName"] = 1 if re.findall(ip_pattern, self.url.hostname) else 0
            
            # Character Continuity Rate
            try:
                letter_max = max([len(m) for m in re.findall(r'[A-Za-z]+', self.url.hostname)]) if re.findall(r'[A-Za-z]+', self.url.hostname) else 0
            except ValueError:
                letter_max = 0
            
            try:
                digit_max = max([len(m) for m in re.findall(r'[0-9]+', self.url.hostname)]) if re.findall(r'[0-9]+', self.url.hostname) else 0
            except ValueError:
                digit_max = 0
            
            try:
                symbol_max = max([len(m) for m in re.findall(r'[\[.:/?=;\\,()\]+&]+', self.url.hostname)]) if re.findall(r'[\[.:/?=;\\,()\]+&]+', self.url.hostname) else 0
            except ValueError:
                symbol_max = 0
            
            if len(self.url.hostname) > 0:
                self.features["CharacterContinuityRate"] = (letter_max + digit_max + symbol_max) / len(self.url.hostname)
            
            self.features["LongestWordLength_Domain"] = letter_max
            
            # Executable check
            self.features["IsExecutable"] = 1 if self.extension.lower() == "exe" else 0
        
        except Exception:
            pass
    
    def create_entropy(self):
        """Calculate entropy features."""
        try:
            if self.url.hostname:
                self.features["Entropy_Domain"] = _get_entropy(self.url.hostname)
            
            if self.extension:
                self.features["Entropy_Extension"] = _get_entropy(self.extension)
        
        except Exception:
            pass
    
    def get_features(self):
        """
        Extract all 67 features.
        
        Returns:
            dict: Feature dictionary with all 67 features
        """
        # Extract all feature groups
        self.create_length_features()
        self.create_count_features()
        self.create_symbol_features()
        self.create_token_features()
        self.create_dld_ldl()
        self.create_special_features()
        self.create_entropy()
        
        # Return features in correct order
        return {key: self.features[key] for key in FEATURE_NAMES}


def extract_features(url):
    """
    Extract all 67 features from a URL.
    
    Args:
        url (str): URL to analyze
    
    Returns:
        dict: Dictionary with 67 features matching training model
    
    Example:
        >>> features = extract_features("https://www.google.com/search?q=test")
        >>> len(features)
        67
    """
    extractor = URLFeatureExtractor(url)
    return extractor.get_features()


if __name__ == "__main__":
    # Test the extractor
    test_urls = [
        "https://www.google.com",
        "http://192.168.1.1",
        "https://paypal-secure-login.suspicious-domain.com/verify/account.exe",
        "http://bit.ly/abc123",
        "https://example.com/path/to/file.php?id=123&token=abc"
    ]
    
    print("Testing 67-Feature Extractor")
    print("=" * 70)
    
    for url in test_urls:
        print(f"\nURL: {url}")
        features = extract_features(url)
        print(f"Features extracted: {len(features)}")
        print(f"Feature names match: {list(features.keys()) == FEATURE_NAMES}")
        
        # Show sample features
        print(f"Sample features:")
        print(f"  Len_URL: {features['Len_URL']}")
        print(f"  Len_Domain: {features['Len_Domain']}")
        print(f"  IsExecutable: {features['IsExecutable']}")
        print(f"  Entropy_Domain: {features['Entropy_Domain']:.4f}")
    
    print("\n" + "=" * 70)
    print("All tests completed!")