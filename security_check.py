#!/usr/bin/env python3
"""
Security scanning and validation script for LSTM Sine Wave Demixer.

This script performs comprehensive security checks including:
- Dependency vulnerability scanning (pip-audit or safety)
- Secrets and API key detection in codebase
- Static code analysis (bandit)
- Security report generation

Usage:
    python3 security_check.py [OPTIONS]

Examples:
    # Run all security checks
    python3 security_check.py

    # Run specific checks
    python3 security_check.py --skip-deps --skip-bandit

    # Generate detailed report
    python3 security_check.py --verbose --output security_report.txt
"""

import os
import re
import sys
import argparse
import subprocess
from pathlib import Path
from datetime import datetime


class SecurityScanner:
    """Comprehensive security scanner for the project."""

    def __init__(self, verbose=False):
        """
        Initialize the security scanner.

        Args:
            verbose (bool): Enable verbose output
        """
        self.verbose = verbose
        self.issues = []
        self.warnings = []
        self.project_root = Path(__file__).parent

    def print_header(self, title):
        """Print a formatted section header."""
        print(f"\n{'='*70}")
        print(f"  {title}")
        print(f"{'='*70}\n")

    def print_success(self, message):
        """Print a success message."""
        print(f"✅ {message}")

    def print_warning(self, message):
        """Print a warning message."""
        print(f"⚠️  {message}")
        self.warnings.append(message)

    def print_error(self, message):
        """Print an error message."""
        print(f"❌ {message}")
        self.issues.append(message)

    def print_info(self, message):
        """Print an info message."""
        if self.verbose:
            print(f"ℹ️  {message}")

    def check_dependency_vulnerabilities(self):
        """
        Scan dependencies for known vulnerabilities.

        Uses pip-audit if available, falls back to safety.
        """
        self.print_header("DEPENDENCY VULNERABILITY SCAN")

        # Try pip-audit first
        try:
            self.print_info("Attempting to use pip-audit...")
            result = subprocess.run(
                ['pip-audit', '--desc', '--format', 'columns'],
                capture_output=True,
                text=True,
                timeout=60
            )

            if result.returncode == 0:
                if "No known vulnerabilities found" in result.stdout or not result.stdout.strip():
                    self.print_success("No vulnerabilities found (pip-audit)")
                else:
                    self.print_error("Vulnerabilities detected by pip-audit:")
                    print(result.stdout)
                return
            else:
                self.print_info("pip-audit check completed with warnings")
                if result.stdout:
                    print(result.stdout)
                if result.stderr:
                    print(result.stderr)

        except FileNotFoundError:
            self.print_warning("pip-audit not installed. Install with: pip install pip-audit")
        except subprocess.TimeoutExpired:
            self.print_warning("pip-audit timed out")
        except Exception as e:
            self.print_warning(f"pip-audit failed: {e}")

        # Try safety as fallback
        try:
            self.print_info("Attempting to use safety...")
            result = subprocess.run(
                ['safety', 'check', '--json'],
                capture_output=True,
                text=True,
                timeout=60
            )

            if result.returncode == 0:
                self.print_success("No vulnerabilities found (safety)")
            else:
                self.print_warning("safety check completed with warnings")
                if result.stdout:
                    print(result.stdout)

        except FileNotFoundError:
            self.print_warning("safety not installed. Install with: pip install safety")
        except subprocess.TimeoutExpired:
            self.print_warning("safety timed out")
        except Exception as e:
            self.print_info(f"safety check not available: {e}")

        # If neither tool is available, provide instructions
        if not any('pip-audit' in str(w) or 'safety' in str(w) for w in self.warnings):
            return

        print("\n💡 To install security scanning tools:")
        print("   pip install pip-audit safety")

    def check_secrets(self):
        """
        Scan codebase for potential secrets and API keys.

        Uses regex patterns to detect common secret patterns.
        """
        self.print_header("SECRETS AND API KEY DETECTION")

        # Common secret patterns
        patterns = {
            'AWS Access Key': re.compile(r'AKIA[0-9A-Z]{16}'),
            'Generic API Key': re.compile(r'(?i)(api[_-]?key|apikey|api[_-]?secret)\s*[=:]\s*["\']?([a-zA-Z0-9_\-]{20,})["\']?'),
            'Generic Secret': re.compile(r'(?i)(secret|password|passwd|pwd)\s*[=:]\s*["\']([^"\']{8,})["\']'),
            'Private Key': re.compile(r'-----BEGIN (RSA |DSA |EC )?PRIVATE KEY-----'),
            'GitHub Token': re.compile(r'gh[pousr]_[A-Za-z0-9_]{36,}'),
            'Generic Token': re.compile(r'(?i)token\s*[=:]\s*["\']([a-zA-Z0-9_\-]{20,})["\']'),
            'Connection String': re.compile(r'(?i)(mongodb|mysql|postgres)://[^:]+:[^@]+@'),
        }

        # Files to scan
        extensions = ['.py', '.txt', '.md', '.yml', '.yaml', '.json', '.env', '.sh']
        exclude_dirs = {'.git', '__pycache__', 'venv', '.pytest_cache', 'logs', 'runs', 'data', 'plots'}
        exclude_files = {'security_check.py', 'security_scanning.md'}  # Exclude files that discuss security

        secrets_found = False
        files_scanned = 0

        for root, dirs, files in os.walk(self.project_root):
            # Remove excluded directories
            dirs[:] = [d for d in dirs if d not in exclude_dirs]

            for file in files:
                if file in exclude_files:
                    continue

                file_path = Path(root) / file
                if file_path.suffix not in extensions:
                    continue

                try:
                    with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                        content = f.read()
                        files_scanned += 1

                        for pattern_name, pattern in patterns.items():
                            matches = pattern.finditer(content)
                            for match in matches:
                                secrets_found = True
                                line_num = content[:match.start()].count('\n') + 1
                                self.print_error(
                                    f"Potential {pattern_name} found in {file_path.relative_to(self.project_root)}:{line_num}"
                                )
                                if self.verbose:
                                    print(f"   Context: {match.group(0)[:50]}...")

                except Exception as e:
                    self.print_info(f"Could not scan {file_path}: {e}")

        if not secrets_found:
            self.print_success(f"No secrets detected in {files_scanned} files")
        else:
            print("\n⚠️  If these are false positives, ensure they are in test files or examples.")
            print("   Real secrets should be stored in environment variables or secure vaults.")

    def check_bandit(self):
        """
        Run bandit static security analysis on source code.

        Detects common security issues in Python code.
        """
        self.print_header("STATIC CODE ANALYSIS (BANDIT)")

        try:
            self.print_info("Running bandit on src/ directory...")
            result = subprocess.run(
                ['bandit', '-r', 'src/', '-f', 'screen', '-ll'],
                capture_output=True,
                text=True,
                timeout=60
            )

            # Bandit returns non-zero if issues found
            if result.returncode == 0:
                self.print_success("No high or medium severity issues found")
            else:
                if "No issues identified" in result.stdout:
                    self.print_success("No issues identified by bandit")
                else:
                    self.print_warning("Bandit identified potential issues:")
                    print(result.stdout)

        except FileNotFoundError:
            self.print_warning("bandit not installed. Install with: pip install bandit")
            print("\n💡 To install bandit:")
            print("   pip install bandit")
        except subprocess.TimeoutExpired:
            self.print_warning("bandit timed out")
        except Exception as e:
            self.print_warning(f"bandit check failed: {e}")

    def check_gitignore(self):
        """
        Verify .gitignore includes common sensitive file patterns.
        """
        self.print_header("GITIGNORE VERIFICATION")

        gitignore_path = self.project_root / '.gitignore'

        # Patterns that should be in .gitignore
        required_patterns = [
            '*.env',
            '.env',
            '*.key',
            '*.pem',
            'secrets.*',
            '__pycache__',
            '*.pyc',
        ]

        if not gitignore_path.exists():
            self.print_error(".gitignore file not found")
            return

        try:
            with open(gitignore_path, 'r') as f:
                gitignore_content = f.read()

            missing_patterns = []
            for pattern in required_patterns:
                if pattern not in gitignore_content:
                    missing_patterns.append(pattern)

            if missing_patterns:
                self.print_warning(f"Consider adding to .gitignore: {', '.join(missing_patterns)}")
            else:
                self.print_success("Common sensitive patterns are in .gitignore")

        except Exception as e:
            self.print_warning(f"Could not check .gitignore: {e}")

    def check_file_permissions(self):
        """
        Check for overly permissive file permissions.
        """
        self.print_header("FILE PERMISSIONS CHECK")

        sensitive_files = ['.env', 'secrets.txt', '*.key', '*.pem']
        issues_found = False

        for pattern in sensitive_files:
            for file_path in self.project_root.rglob(pattern):
                try:
                    mode = file_path.stat().st_mode
                    # Check if world-readable (others can read)
                    if mode & 0o004:
                        self.print_warning(f"File is world-readable: {file_path.relative_to(self.project_root)}")
                        issues_found = True
                except Exception as e:
                    self.print_info(f"Could not check permissions for {file_path}: {e}")

        if not issues_found:
            self.print_success("No overly permissive sensitive files found")

    def generate_report(self):
        """Generate a summary report of all findings."""
        self.print_header("SECURITY SCAN SUMMARY")

        print(f"Scan Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"Project: LSTM Sine Wave Demixer")
        print(f"\nResults:")
        print(f"  Critical Issues: {len(self.issues)}")
        print(f"  Warnings: {len(self.warnings)}")

        if self.issues:
            print(f"\n❌ Critical Issues Found:")
            for issue in self.issues:
                print(f"   - {issue}")

        if self.warnings:
            print(f"\n⚠️  Warnings:")
            for warning in self.warnings:
                print(f"   - {warning}")

        if not self.issues and not self.warnings:
            print(f"\n✅ No security issues detected!")

        # Recommendations
        print(f"\n📋 Recommendations:")
        print(f"   1. Regularly update dependencies: pip install -U -r requirements.txt")
        print(f"   2. Never commit secrets or API keys to version control")
        print(f"   3. Use environment variables for sensitive configuration")
        print(f"   4. Run security scans before each release")
        print(f"   5. Review and address all warnings")

        return len(self.issues) == 0

    def run_all_checks(self, skip_deps=False, skip_bandit=False):
        """
        Run all security checks.

        Args:
            skip_deps (bool): Skip dependency vulnerability scan
            skip_bandit (bool): Skip bandit static analysis

        Returns:
            bool: True if no critical issues found
        """
        print("\n" + "="*70)
        print("  LSTM SINE WAVE DEMIXER - SECURITY SCAN")
        print("="*70)

        if not skip_deps:
            self.check_dependency_vulnerabilities()

        self.check_secrets()

        if not skip_bandit:
            self.check_bandit()

        self.check_gitignore()
        self.check_file_permissions()

        return self.generate_report()


def main():
    """Main entry point for security scanner."""
    parser = argparse.ArgumentParser(
        description='Run security scans on LSTM Sine Wave Demixer project',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run all security checks
  python3 security_check.py

  # Run with verbose output
  python3 security_check.py --verbose

  # Skip dependency scan (faster)
  python3 security_check.py --skip-deps

  # Skip bandit static analysis
  python3 security_check.py --skip-bandit

  # Run specific checks only
  python3 security_check.py --skip-deps --skip-bandit

Notes:
  - Install optional tools: pip install pip-audit safety bandit
  - Run regularly, especially before releases
  - Address all critical issues before deployment
        """)

    parser.add_argument(
        '--verbose', '-v',
        action='store_true',
        help='Enable verbose output')

    parser.add_argument(
        '--skip-deps',
        action='store_true',
        help='Skip dependency vulnerability scan')

    parser.add_argument(
        '--skip-bandit',
        action='store_true',
        help='Skip bandit static code analysis')

    parser.add_argument(
        '--output', '-o',
        type=str,
        help='Save report to file')

    args = parser.parse_args()

    # Create scanner and run checks
    scanner = SecurityScanner(verbose=args.verbose)

    # Redirect output to file if specified
    if args.output:
        import sys
        original_stdout = sys.stdout
        with open(args.output, 'w') as f:
            sys.stdout = f
            success = scanner.run_all_checks(
                skip_deps=args.skip_deps,
                skip_bandit=args.skip_bandit
            )
            sys.stdout = original_stdout
        print(f"\n📄 Security report saved to: {args.output}")
    else:
        success = scanner.run_all_checks(
            skip_deps=args.skip_deps,
            skip_bandit=args.skip_bandit
        )

    # Return appropriate exit code
    if success:
        print("\n✅ Security scan completed successfully!")
        return 0
    else:
        print("\n⚠️  Security scan completed with issues. Please review and address.")
        return 1


if __name__ == '__main__':
    sys.exit(main())
