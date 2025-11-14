# Security Scanning and Hardening Guide

## Overview

This document describes the security practices, scanning tools, and input validation implemented in the LSTM Sine Wave Demixer project to ensure secure development and deployment.

## Table of Contents

1. [Security Tools](#security-tools)
2. [Running Security Scans](#running-security-scans)
3. [Input Validation](#input-validation)
4. [Interpreting Results](#interpreting-results)
5. [Security Best Practices](#security-best-practices)
6. [Vulnerability Management](#vulnerability-management)
7. [Incident Response](#incident-response)

---

## Security Tools

### 1. Security Check Script

The project includes a comprehensive `security_check.py` script that performs multiple security scans:

**Location:** `security_check.py` (project root)

**Features:**
- Dependency vulnerability scanning (pip-audit/safety)
- Secrets and API key detection
- Static code analysis (bandit)
- .gitignore verification
- File permissions check
- Comprehensive security reporting

### 2. Dependency Scanners

#### pip-audit
Modern vulnerability scanner for Python dependencies.

```bash
# Install
pip install pip-audit

# Run
pip-audit --desc --format columns
```

#### safety
Alternative dependency vulnerability scanner.

```bash
# Install
pip install safety

# Run
safety check
```

### 3. Static Analysis Tools

#### bandit
Security-focused static analyzer for Python code.

```bash
# Install
pip install bandit

# Run on src directory
bandit -r src/ -f screen -ll
```

---

## Running Security Scans

### Quick Start

#### Run All Security Checks

```bash
# Run complete security scan
python3 security_check.py
```

**Expected Output:**
```
======================================================================
  LSTM SINE WAVE DEMIXER - SECURITY SCAN
======================================================================

======================================================================
  DEPENDENCY VULNERABILITY SCAN
======================================================================

✅ No vulnerabilities found (pip-audit)

======================================================================
  SECRETS AND API KEY DETECTION
======================================================================

✅ No secrets detected in 45 files

======================================================================
  STATIC CODE ANALYSIS (BANDIT)
======================================================================

✅ No high or medium severity issues found

======================================================================
  GITIGNORE VERIFICATION
======================================================================

✅ Common sensitive patterns are in .gitignore

======================================================================
  FILE PERMISSIONS CHECK
======================================================================

✅ No overly permissive sensitive files found

======================================================================
  SECURITY SCAN SUMMARY
======================================================================

Scan Date: 2024-01-15 10:30:00
Project: LSTM Sine Wave Demixer

Results:
  Critical Issues: 0
  Warnings: 0

✅ No security issues detected!
```

### Advanced Usage

#### Verbose Mode

```bash
# Run with detailed output
python3 security_check.py --verbose
```

#### Skip Specific Checks

```bash
# Skip dependency scan (faster for local dev)
python3 security_check.py --skip-deps

# Skip bandit analysis
python3 security_check.py --skip-bandit

# Skip both
python3 security_check.py --skip-deps --skip-bandit
```

#### Save Report to File

```bash
# Generate report file
python3 security_check.py --output security_report.txt
```

### Individual Tool Usage

#### Run pip-audit Only

```bash
pip-audit --desc --format columns
```

#### Run safety Only

```bash
safety check --json
```

#### Run bandit Only

```bash
# All severity levels
bandit -r src/ -f screen

# Medium and high only
bandit -r src/ -f screen -ll

# With confidence levels
bandit -r src/ -f screen -ll -i
```

---

## Input Validation

### Overview

All CLI scripts implement comprehensive input validation to prevent security issues and improve robustness.

### Validation Rules

#### data.py - Dataset Generation

| Parameter | Validation Rules |
|-----------|------------------|
| `--fs` | Must be positive, max 1MHz |
| `--tmax` | Must be positive, max 1 hour (3600s) |
| `--n-train` | Must be positive, max 10M samples |
| `--n-test` | Must be positive, max 10M samples |
| `--train-seed` | Must be non-negative |
| `--test-seed` | Must be non-negative |
| `--out` | Path traversal check, warns on suspicious paths |

**Example Validation:**
```bash
# ❌ Invalid: Negative sampling rate
python3 src/data.py --fs -1000
Error: Invalid argument - Sampling rate must be positive, got -1000

# ❌ Invalid: Too many samples
python3 src/data.py --n-train 20000000
Error: Invalid argument - Too many training samples (max 10M), got 20000000

# ✅ Valid
python3 src/data.py --fs 1000 --n-train 40000
```

#### train.py - Training

| Parameter | Validation Rules |
|-----------|------------------|
| `--epochs` | Must be positive, max 10,000 |
| `--batch-size` | Must be positive, max 100,000 |
| `--hidden` | Must be positive, max 10,000 |
| `--lr` | Must be positive, warns if > 1.0 |
| `--weight-decay` | Must be non-negative, max 1.0 |
| `--seed` | Must be non-negative |
| `--num-workers` | Must be non-negative, max 32 |
| `--use-gpu` | Must be in [auto, cuda, mps, cpu, yes, no] |
| `--data` | Path traversal check |
| `--save-dir` | Path traversal check |

**Example Validation:**
```bash
# ❌ Invalid: Negative epochs
python3 src/train.py --data data/ --epochs -10
Error: Invalid argument - epochs must be positive, got -10

# ❌ Invalid: Invalid GPU option
python3 src/train.py --data data/ --use-gpu invalid
Error: Invalid argument - Invalid --use-gpu option: 'invalid'. Valid options: auto, cuda, mps, cpu, yes, no

# ✅ Valid
python3 src/train.py --data data/ --epochs 20 --use-gpu auto
```

#### eval.py - Evaluation

| Parameter | Validation Rules |
|-----------|------------------|
| `--hidden` | Must be positive, max 10,000 |
| `--n-plot-samples` | Must be positive, max 1M |
| `--split` | Must be 'train' or 'test' |
| `--ckpt` | File must exist |
| `--use-gpu` | Must be in [auto, cuda, mps, cpu, yes, no] |
| `--data` | Path traversal check |
| `--plots-dir` | Path traversal check |

**Example Validation:**
```bash
# ❌ Invalid: Checkpoint doesn't exist
python3 src/eval.py --data data/ --ckpt nonexistent.pt
Error: Invalid argument - Checkpoint file not found: nonexistent.pt

# ❌ Invalid: Too many plot samples
python3 src/eval.py --data data/ --ckpt runs/best.pt --n-plot-samples 2000000
Error: Invalid argument - n_plot_samples too large (max 1M), got 2000000

# ✅ Valid
python3 src/eval.py --data data/ --ckpt runs/best.pt --n-plot-samples 2000
```

### Security Features

#### Path Traversal Prevention

All scripts validate paths to prevent directory traversal attacks:

```python
# Security check in scripts
if '..' in args.data or '..' in args.save_dir:
    print(f"Warning: Paths contain '..' which may be a security risk")
    print(f"  Data path: {os.path.abspath(args.data)}")
    print(f"  Save path: {os.path.abspath(args.save_dir)}")
```

#### Resource Limits

All numeric inputs have reasonable upper bounds to prevent:
- Memory exhaustion
- Excessive computation time
- Disk space exhaustion

---

## Interpreting Results

### Dependency Vulnerabilities

#### No Vulnerabilities

```
✅ No vulnerabilities found (pip-audit)
```

**Action:** None required. Dependencies are secure.

#### Vulnerabilities Found

```
❌ Vulnerabilities detected by pip-audit:
Name         Version  ID              Fix Version
----------   -------  --------------  -----------
numpy        1.19.0   PYSEC-2021-123  1.22.0
```

**Actions:**
1. Update the vulnerable package: `pip install --upgrade numpy`
2. Test the application after update
3. Update `requirements.txt` if needed
4. Re-run security scan to verify fix

### Secrets Detection

#### No Secrets

```
✅ No secrets detected in 45 files
```

**Action:** None required.

#### Secrets Found

```
❌ Potential Generic API Key found in src/config.py:42
   Context: api_key = "sk_test_1234567890abcdef"
```

**Actions:**
1. **Never commit real secrets!**
2. Remove the secret from the file
3. Add to environment variables:
   ```bash
   export API_KEY="your_actual_key"
   ```
4. Update code to use environment variables:
   ```python
   import os
   api_key = os.environ.get('API_KEY')
   ```
5. Add pattern to .gitignore if it's a config file
6. If already committed, consider key rotation

### Bandit Static Analysis

#### No Issues

```
✅ No high or medium severity issues found
```

**Action:** None required.

#### Issues Found

```
⚠️  Bandit identified potential issues:
>> Issue: [B608:hardcoded_sql_expressions] Possible SQL injection vector
   Severity: Medium   Confidence: Low
   Location: src/database.py:45
   More Info: https://bandit.readthedocs.io/en/latest/
```

**Actions:**
1. Review the flagged code
2. Assess if it's a real vulnerability or false positive
3. If real, fix the issue (e.g., use parameterized queries)
4. If false positive, add `# nosec` comment with justification:
   ```python
   sql = f"SELECT * FROM users WHERE id = {user_id}"  # nosec - user_id is validated
   ```
5. Re-run scan to verify

### Gitignore Verification

#### Warning

```
⚠️  Consider adding to .gitignore: *.env, .env, *.key
```

**Actions:**
1. Add missing patterns to `.gitignore`
2. Verify no sensitive files are already tracked:
   ```bash
   git ls-files | grep -E '\.(env|key|pem)$'
   ```
3. If sensitive files are tracked, remove them:
   ```bash
   git rm --cached sensitive_file.env
   git commit -m "Remove sensitive file"
   ```

---

## Security Best Practices

### Development Practices

#### 1. Never Commit Secrets

**Bad:**
```python
# config.py
API_KEY = "sk_live_1234567890abcdef"  # ❌ Never do this!
DATABASE_URL = "mongodb://user:pass@host/db"  # ❌ Never do this!
```

**Good:**
```python
# config.py
import os

API_KEY = os.environ.get('API_KEY')  # ✅ Use environment variables
DATABASE_URL = os.environ.get('DATABASE_URL')  # ✅ Use environment variables

if not API_KEY:
    raise ValueError("API_KEY environment variable not set")
```

#### 2. Validate All Inputs

```python
# Always validate user inputs
def process_data(count):
    if count < 0:
        raise ValueError(f"count must be non-negative, got {count}")
    if count > 1000000:
        raise ValueError(f"count too large (max 1M), got {count}")
    # ... process data
```

#### 3. Use Parameterized Queries

If using databases (not in this project):

**Bad:**
```python
# SQL injection vulnerability
query = f"SELECT * FROM users WHERE name = '{user_input}'"  # ❌
```

**Good:**
```python
# Parameterized query
query = "SELECT * FROM users WHERE name = ?"  # ✅
cursor.execute(query, (user_input,))
```

#### 4. Keep Dependencies Updated

```bash
# Check for outdated packages
pip list --outdated

# Update all packages (test after!)
pip install -U -r requirements.txt

# Or update individual packages
pip install --upgrade numpy torch
```

#### 5. Run Security Scans Regularly

- **Before every commit:** Quick scan
- **Before pull requests:** Full scan
- **Weekly:** Dependency vulnerability scan
- **Before releases:** Comprehensive security audit

### Deployment Practices

#### 1. Use Virtual Environments

```bash
# Create isolated environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

#### 2. Restrict File Permissions

```bash
# Make sensitive files readable only by owner
chmod 600 .env
chmod 600 *.key
chmod 600 *.pem
```

#### 3. Use HTTPS/TLS

- Always use HTTPS for API calls
- Validate SSL certificates
- Use TLS 1.2 or higher

#### 4. Implement Logging

```python
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Log security events (but not sensitive data!)
logger.info(f"User {username} logged in")  # ✅
logger.info(f"Password: {password}")  # ❌ Never log passwords!
```

---

## Vulnerability Management

### Response Timeline

| Severity | Response Time | Fix Timeline |
|----------|--------------|--------------|
| **Critical** | Immediate (< 4 hours) | < 24 hours |
| **High** | Same day (< 24 hours) | < 7 days |
| **Medium** | < 7 days | < 30 days |
| **Low** | < 30 days | Next release |

### Vulnerability Workflow

1. **Detection**
   - Automated scans detect vulnerability
   - Or manual report received

2. **Assessment**
   - Verify vulnerability is real
   - Assess severity and impact
   - Determine exploitability

3. **Remediation**
   - Update dependency version
   - Apply patch
   - Implement workaround if no patch available

4. **Verification**
   - Re-run security scans
   - Test application functionality
   - Verify vulnerability is fixed

5. **Documentation**
   - Update CHANGELOG
   - Document in security advisory
   - Notify users if necessary

### Example Remediation

```bash
# 1. Identify vulnerability
pip-audit
# Output: numpy 1.19.0 has vulnerability PYSEC-2021-123

# 2. Update package
pip install --upgrade numpy==1.22.0

# 3. Update requirements.txt
echo "numpy==1.22.0" >> requirements.txt

# 4. Test
pytest tests/

# 5. Verify fix
pip-audit
# Output: No vulnerabilities found

# 6. Commit
git add requirements.txt
git commit -m "fix: update numpy to 1.22.0 (PYSEC-2021-123)"
```

---

## Incident Response

### Security Incident Types

1. **Leaked Credentials**
   - API keys, passwords, tokens committed to git

2. **Dependency Vulnerability**
   - Known CVE in project dependency

3. **Code Vulnerability**
   - SQL injection, XSS, path traversal, etc.

4. **Unauthorized Access**
   - Compromise of deployment environment

### Incident Response Plan

#### 1. Detection & Containment

- **Immediately revoke** compromised credentials
- **Isolate** affected systems if possible
- **Document** everything

#### 2. Assessment

- Determine scope of incident
- Identify what data was exposed
- Assess potential impact

#### 3. Remediation

- Fix the vulnerability
- Update all affected systems
- Implement additional controls

#### 4. Recovery

- Verify systems are secure
- Resume normal operations
- Monitor for recurrence

#### 5. Post-Incident

- Conduct root cause analysis
- Update security practices
- Train team on lessons learned
- Update documentation

### Emergency Contacts

For security issues:
1. Open a **private** security advisory on GitHub
2. Email project maintainers (see README)
3. Do NOT disclose publicly until patched

---

## Compliance and Standards

### Followed Standards

- **OWASP Top 10**: Web application security risks
- **CWE Top 25**: Most dangerous software weaknesses
- **NIST Cybersecurity Framework**: Security best practices

### Security Checklist

- [x] Input validation on all user inputs
- [x] No hardcoded secrets
- [x] Dependencies scanned for vulnerabilities
- [x] Static code analysis performed
- [x] Secure file permissions
- [x] Path traversal protection
- [x] Resource limits to prevent DoS
- [x] Sensitive files in .gitignore
- [x] Security documentation
- [x] Automated security tests

---

## Testing Security

### Running Security Tests

```bash
# Run security-specific tests
pytest tests/test_security.py -v

# Run all tests with coverage
pytest tests/ --cov=src --cov-report=term-missing
```

### Manual Security Testing

#### Test Input Validation

```bash
# Try negative values
python3 src/train.py --data data/ --epochs -10

# Try excessive values
python3 src/train.py --data data/ --epochs 99999999

# Try path traversal
python3 src/train.py --data ../../etc/passwd --epochs 10

# Try invalid enum values
python3 src/train.py --data data/ --use-gpu invalid
```

#### Test Secrets Detection

```bash
# Run security check
python3 security_check.py --verbose

# Should detect no secrets in codebase
```

---

## Continuous Security

### Pre-Commit Checks

Create `.git/hooks/pre-commit`:

```bash
#!/bin/bash
# Run quick security check before commit

echo "Running security checks..."

# Check for secrets
if python3 security_check.py --skip-deps --skip-bandit | grep "❌"; then
    echo "Security issues detected! Please fix before committing."
    exit 1
fi

echo "Security checks passed!"
exit 0
```

### CI/CD Integration

Add to GitHub Actions workflow:

```yaml
name: Security Scan

on: [push, pull_request]

jobs:
  security:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v2
      - name: Set up Python
        uses: actions/setup-python@v2
        with:
          python-version: '3.9'
      - name: Install dependencies
        run: |
          pip install -r requirements.txt
          pip install pip-audit safety bandit
      - name: Run security scan
        run: python3 security_check.py
```

---

## Additional Resources

### Tools

- **pip-audit**: https://github.com/pypa/pip-audit
- **safety**: https://github.com/pyupio/safety
- **bandit**: https://bandit.readthedocs.io/

### Learning Resources

- **OWASP Top 10**: https://owasp.org/www-project-top-ten/
- **Python Security Best Practices**: https://python.readthedocs.io/en/stable/library/security_warnings.html
- **CWE Top 25**: https://cwe.mitre.org/top25/

### Related Documentation

- [README.md](../README.md) - General usage and setup
- [ARCHITECTURE.md](ARCHITECTURE.md) - System architecture
- [Quality Checklist](quality_checklist.md) - ISO 25010 quality standards

---

**Last Updated:** 2024
**Version:** 1.0
**Maintainer:** Project Team

---

## Summary

This security guide provides comprehensive documentation for:
- ✅ Running security scans
- ✅ Interpreting scan results
- ✅ Input validation rules
- ✅ Security best practices
- ✅ Vulnerability management
- ✅ Incident response

**Remember:** Security is an ongoing process, not a one-time task. Run scans regularly and stay vigilant!
