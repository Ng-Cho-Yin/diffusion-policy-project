#!/bin/bash
# Git 仓库初始化脚本

echo "=========================================="
echo "Setting up Diffusion Policy Git Repository"
echo "=========================================="

# 检查是否在项目目录中
if [ ! -f "requirements.txt" ]; then
    echo "Error: Please run this script from the project root directory"
    exit 1
fi

# 初始化 Git 仓库（如果不存在）
if [ ! -d ".git" ]; then
    echo "→ Initializing Git repository..."
    git init
    echo "✓ Git repository initialized"
else
    echo "✓ Git repository already exists"
fi

# 添加文件
echo "→ Adding files to staging area..."
git add README.md
git add requirements.txt
git add config.yaml
git add .gitignore
git add setup_repo.sh
git add *.py

echo "✓ Files staged"

# 检查 Git 配置
if [ -z "$(git config --global user.name)" ] || [ -z "$(git config --global user.email)" ]; then
    echo ""
    echo "⚠️  Git user not configured"
    echo "Please run:"
    echo "  git config --global user.name 'Your Name'"
    echo "  git config --global user.email 'your.email@example.com'"
    echo ""
    echo "Then run: git commit -m 'Initial commit'"
else
    # 提交初始版本
    echo "→ Creating initial commit..."
    git commit -m "Initial commit: Diffusion Policy implementation

- Environment setup with MuJoCo/robosuite
- Keyboard teleoperation controller
- Data collection with Zarr storage
- Diffusion Policy model architecture
- DDPM noise scheduler
- Training pipeline with checkpointing
- Inference and evaluation scripts
- Configuration and documentation"
    
    echo "✓ Initial commit created"
fi

# 创建 .gitattributes（用于处理大文件）
if [ ! -f ".gitattributes" ]; then
    echo "→ Creating .gitattributes..."
    cat > .gitattributes << 'EOF'
# Git LFS for large files
*.pt filter=lfs diff=lfs merge=lfs -text
*.pth filter=lfs diff=lfs merge=lfs -text
*.zarr filter=lfs diff=lfs merge=lfs -text
*.h5 filter=lfs diff=lfs merge=lfs -text
*.hdf5 filter=lfs diff=lfs merge=lfs -text
EOF
    echo "✓ .gitattributes created"
    git add .gitattributes
fi

echo ""
echo "=========================================="
echo "Repository setup complete!"
echo "=========================================="
echo ""
echo "Project structure:"
tree -L 1 -I '__pycache__|*.pyc|.git' 2>/dev/null || ls -F | grep -v __pycache__
echo ""
echo "Next steps:"
echo "1. Install dependencies: pip install -r requirements.txt"
echo "2. Test environment: python env_setup.py"
echo "3. Collect data: python collect_demonstrations.py"
echo "4. Train model: python train.py"
echo "5. Run inference: python inference.py -c checkpoints/best_model.pt"
echo ""
echo "To push to remote repository:"
echo "  git remote add origin <your-repo-url>"
echo "  git push -u origin main"
