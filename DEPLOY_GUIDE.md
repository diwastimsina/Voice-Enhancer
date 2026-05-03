# Deploying to GitHub

Step-by-step guide to push this project to https://github.com/diwastimsina/Voice-Enhancer

## Prerequisites

- Git installed on your Mac (check with `git --version`)
- The repo created at https://github.com/diwastimsina/Voice-Enhancer
- A GitHub Personal Access Token (instructions below)

## Step 1: Create the empty repo on GitHub

1. Go to https://github.com/new
2. Repository name: `Voice-Enhancer`
3. Description: "Studio-quality voice processing for podcast and YouTube recordings. Runs locally on Mac."
4. Public
5. **Do NOT check** "Add a README file"
6. **Do NOT add** a .gitignore
7. **Do NOT add** a license
8. Click "Create repository"

Leave the repo completely empty so we don't get conflicts on first push.

## Step 2: Get a GitHub Personal Access Token

GitHub no longer accepts your password for git operations. You need a token.

1. Go to https://github.com/settings/tokens
2. Click "Generate new token (classic)"
3. Note: "Mac local"
4. Expiration: 90 days (or whatever you prefer)
5. Scopes: check the `repo` box
6. Click "Generate token" at the bottom
7. Copy the token immediately (you won't see it again)
8. Save it somewhere safe for the next step

## Step 3: First-time git setup (skip if already configured)

```bash
git config --global user.name "Diwas Timsina"
git config --global user.email "your-github-email@example.com"
```

Use the same email tied to your GitHub account.

## Step 4: Push everything

In Terminal, navigate to this folder:

```bash
cd ~/Downloads/voice-enhancer
# Adjust the path to wherever you unzipped this folder
```

Then run these commands in order:

```bash
git init
git add .
git commit -m "Initial commit: Voice Enhancer with desktop GUI and full audio processing pipeline"
git branch -M main
git remote add origin https://github.com/diwastimsina/Voice-Enhancer.git
git push -u origin main
```

When git prompts you:
- Username: `diwastimsina`
- Password: paste the Personal Access Token from Step 2

That's it. Refresh the GitHub page and your code is live.

## After the push: polish the GitHub page

1. Go to your repo page
2. Click the gear icon next to "About" (top right)
3. Add the description
4. Add topics: `audio-processing`, `voice-enhancement`, `noise-suppression`, `python`, `tkinter`, `deepfilternet`, `podcast`, `youtube`
5. Save

## Future updates

After you make changes locally:

```bash
git add .
git commit -m "Describe what you changed"
git push
```

## Troubleshooting

**"fatal: remote origin already exists"**
```bash
git remote remove origin
git remote add origin https://github.com/diwastimsina/Voice-Enhancer.git
```

**"Updates were rejected because the remote contains work that you do not have locally"**

The GitHub repo isn't empty (probably auto-created README). Pull first:
```bash
git pull origin main --allow-unrelated-histories --no-edit
git push -u origin main
```

**"Permission denied" or token not working**

Generate a fresh token at https://github.com/settings/tokens and try again. Make sure you check the `repo` scope.
