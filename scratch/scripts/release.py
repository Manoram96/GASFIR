#!/usr/bin/env python3
"""
Release script for GASFIR package.

This script automates the release process including:
- Version bumping
- Changelog generation
- Tag creation
- Release preparation
"""

import os
import sys
import re
import subprocess
from pathlib import Path
from typing import List, Tuple
import argparse

def run_command(cmd: List[str], check: bool = True) -> str:
    """Run a shell command and return the output."""
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=check)
        return result.stdout.strip()
    except subprocess.CalledProcessError as e:
        print(f"Error running command {' '.join(cmd)}: {e}")
        if check:
            sys.exit(1)
        return ""

def get_current_version() -> str:
    """Get the current version from pyproject.toml."""
    pyproject_path = Path("pyproject.toml")
    with open(pyproject_path, 'r') as f:
        content = f.read()
    
    match = re.search(r'version\s*=\s*["\']([^"\']+)["\']', content)
    if match:
        return match.group(1)
    else:
        raise ValueError("Could not find version in pyproject.toml")

def bump_version(version: str, bump_type: str) -> str:
    """Bump version according to semantic versioning."""
    major, minor, patch = map(int, version.split('.'))
    
    if bump_type == 'major':
        major += 1
        minor = 0
        patch = 0
    elif bump_type == 'minor':
        minor += 1
        patch = 0
    elif bump_type == 'patch':
        patch += 1
    else:
        raise ValueError(f"Invalid bump type: {bump_type}")
    
    return f"{major}.{minor}.{patch}"

def update_version_in_file(filepath: Path, old_version: str, new_version: str):
    """Update version in a file."""
    with open(filepath, 'r') as f:
        content = f.read()
    
    # Replace version in pyproject.toml format
    content = re.sub(
        rf'version\s*=\s*["\']{re.escape(old_version)}["\']',
        f'version = "{new_version}"',
        content
    )
    
    # Replace version in __init__.py format
    content = re.sub(
        rf'__version__\s*=\s*["\']{re.escape(old_version)}["\']',
        f'__version__ = "{new_version}"',
        content
    )
    
    with open(filepath, 'w') as f:
        f.write(content)

def update_version_files(new_version: str):
    """Update version in all relevant files."""
    old_version = get_current_version()
    
    # Update pyproject.toml
    update_version_in_file(Path("pyproject.toml"), old_version, new_version)
    
    # Update __init__.py
    init_file = Path("src/gasfir/__init__.py")
    if init_file.exists():
        update_version_in_file(init_file, old_version, new_version)
    
    # Update docs/conf.py
    conf_file = Path("docs/conf.py")
    if conf_file.exists():
        update_version_in_file(conf_file, old_version, new_version)
    
    print(f"Updated version from {old_version} to {new_version}")

def generate_changelog(version: str) -> str:
    """Generate changelog for the new version."""
    # Get commits since last tag
    last_tag = run_command(["git", "describe", "--tags", "--abbrev=0"], check=False)
    if last_tag:
        commits = run_command(["git", "log", f"{last_tag}..HEAD", "--oneline"])
    else:
        commits = run_command(["git", "log", "--oneline"])
    
    changelog = f"# Changelog for version {version}\n\n"
    changelog += f"## [{version}] - {run_command(['date', '+%Y-%m-%d'])}\n\n"
    
    # Categorize commits
    features = []
    fixes = []
    docs = []
    other = []
    
    for commit in commits.split('\n'):
        if not commit.strip():
            continue
        
        hash_id, message = commit.split(' ', 1)
        
        if message.startswith('feat:'):
            features.append(f"- {message[5:]}")
        elif message.startswith('fix:'):
            fixes.append(f"- {message[4:]}")
        elif message.startswith('docs:'):
            docs.append(f"- {message[5:]}")
        else:
            other.append(f"- {message}")
    
    if features:
        changelog += "### Added\n"
        changelog += '\n'.join(features) + '\n\n'
    
    if fixes:
        changelog += "### Fixed\n"
        changelog += '\n'.join(fixes) + '\n\n'
    
    if docs:
        changelog += "### Documentation\n"
        changelog += '\n'.join(docs) + '\n\n'
    
    if other:
        changelog += "### Other\n"
        changelog += '\n'.join(other) + '\n\n'
    
    return changelog

def update_changelog(version: str):
    """Update the CHANGELOG.md file."""
    changelog_content = generate_changelog(version)
    
    changelog_file = Path("CHANGELOG.md")
    if changelog_file.exists():
        with open(changelog_file, 'r') as f:
            existing_content = f.read()
        
        # Insert new changelog at the top
        with open(changelog_file, 'w') as f:
            f.write(changelog_content + '\n' + existing_content)
    else:
        with open(changelog_file, 'w') as f:
            f.write(changelog_content)
    
    print(f"Updated CHANGELOG.md for version {version}")

def check_clean_working_directory():
    """Check if the working directory is clean."""
    status = run_command(["git", "status", "--porcelain"])
    if status:
        print("Error: Working directory is not clean. Please commit or stash changes.")
        print("Uncommitted changes:")
        print(status)
        sys.exit(1)

def run_tests():
    """Run the test suite."""
    print("Running tests...")
    try:
        run_command(["python", "-m", "pytest", "tests/", "-v"])
        print("Tests passed!")
    except subprocess.CalledProcessError:
        print("Tests failed! Aborting release.")
        sys.exit(1)

def build_package():
    """Build the package."""
    print("Building package...")
    run_command(["python", "-m", "build"])
    print("Package built successfully!")

def create_git_tag(version: str):
    """Create a git tag for the release."""
    tag_name = f"v{version}"
    
    # Check if tag already exists
    existing_tags = run_command(["git", "tag", "-l"])
    if tag_name in existing_tags.split('\n'):
        print(f"Warning: Tag {tag_name} already exists!")
        response = input("Do you want to continue? (y/N): ")
        if response.lower() != 'y':
            sys.exit(1)
    
    # Create tag
    run_command(["git", "tag", "-a", tag_name, "-m", f"Release version {version}"])
    print(f"Created git tag: {tag_name}")

def push_release(version: str):
    """Push the release to remote repository."""
    tag_name = f"v{version}"
    
    print("Pushing changes to remote...")
    run_command(["git", "push", "origin", "main"])
    run_command(["git", "push", "origin", tag_name])
    print("Release pushed successfully!")

def main():
    """Main function."""
    parser = argparse.ArgumentParser(description="Release script for GASFIR")
    parser.add_argument(
        "bump_type",
        choices=["major", "minor", "patch"],
        help="Type of version bump"
    )
    parser.add_argument(
        "--skip-tests",
        action="store_true",
        help="Skip running tests"
    )
    parser.add_argument(
        "--skip-build",
        action="store_true",
        help="Skip building package"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would be done without making changes"
    )
    
    args = parser.parse_args()
    
    # Check if we're in the right directory
    if not Path("pyproject.toml").exists():
        print("Error: pyproject.toml not found. Please run from the project root.")
        sys.exit(1)
    
    # Get current version and calculate new version
    current_version = get_current_version()
    new_version = bump_version(current_version, args.bump_type)
    
    print(f"Current version: {current_version}")
    print(f"New version: {new_version}")
    print(f"Bump type: {args.bump_type}")
    
    if args.dry_run:
        print("\nThis is a dry run. No changes will be made.")
        print("Would perform the following actions:")
        print(f"1. Update version from {current_version} to {new_version}")
        print("2. Generate changelog")
        print("3. Run tests")
        print("4. Build package")
        print("5. Create git tag")
        print("6. Push to remote")
        return
    
    # Confirm release
    response = input(f"\nProceed with release {new_version}? (y/N): ")
    if response.lower() != 'y':
        print("Release cancelled.")
        sys.exit(0)
    
    # Check working directory
    check_clean_working_directory()
    
    # Update version files
    print(f"\nUpdating version files...")
    update_version_files(new_version)
    
    # Update changelog
    print("Updating changelog...")
    update_changelog(new_version)
    
    # Run tests
    if not args.skip_tests:
        run_tests()
    
    # Build package
    if not args.skip_build:
        build_package()
    
    # Commit changes
    print("Committing changes...")
    run_command(["git", "add", "."])
    run_command(["git", "commit", "-m", f"Release version {new_version}"])
    
    # Create tag
    create_git_tag(new_version)
    
    # Push to remote
    response = input("Push release to remote? (y/N): ")
    if response.lower() == 'y':
        push_release(new_version)
    
    print(f"\nRelease {new_version} completed successfully!")
    print("\nNext steps:")
    print("1. Create a release on GitLab")
    print("2. The package has been automatically published to TestPyPI")
    print("3. For production releases, manually trigger PyPI publishing in GitLab CI/CD")
    print("4. Update documentation if needed")
    print("\nNote: TestPyPI is used for development and testing.")
    print("PyPI (production) publishing requires manual approval for stable releases.")

if __name__ == "__main__":
    main() 