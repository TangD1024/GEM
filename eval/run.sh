ExtractMethod="naive"
UseRuleMethodFindNode=False
UseEmbeddingFindNode=False
GraphExploreDepth=0
SelectMethod="None"
RoundNum=3
LIB="memos"
VERSION="20250811"
WORKERS=10
TOPK=20
FilePath="/env/Projects/tqd/MemPro/eval/result/best_result_8B_new"
# 设置项目根目录
#echo "Running locomo_answer_networkx.py"
#CUDA_VISIBLE_DEVICES=0
#python script/locomo_answer.py --ExtractMethod $ExtractMethod --UseEmbeddingFindNode $UseEmbeddingFindNode --UseRuleMethodFindNode $UseRuleMethodFindNode --GraphExploreDepth $GraphExploreDepth --SelectMethod $SelectMethod --RoundNum $RoundNum --FilePath $FilePath
#if [ $? -ne 0 ]; then
#    echo "Error running locomo_answer.py"
#    exit 1
#fi

echo "Running locomo_eval.py..."
python script/locomo_eval.py --lib $LIB --version $VERSION --workers $WORKERS --num_runs 3 --FilePath $FilePath --RoundNum $RoundNum
if [ $? -ne 0 ]; then
    echo "Error running locomo_eval.py"
    exit 1
fi

echo "Running locomo_metric.py..."
python script/locomo_metric.py --lib $LIB --version $VERSION --FilePath $FilePath --RoundNum $RoundNum
if [ $? -ne 0 ]; then
    echo "Error running locomo_metric.py"
    exit 1
fi

# for depth in 2 3 4 5; do
#     FilePath="/env/Projects/tqd/GEM/eval/result/depth_explore/depth_${depth}"
    
#     echo "=============================================="
#     echo "Processing depth: $depth"
#     echo "FilePath: $FilePath"
#     echo "=============================================="
    
#     # 创建目录（如果不存在）
#     mkdir -p "$FilePath"
    
#     # 运行 locomo_answer_networkx.py（取消注释并根据需要修改参数）
#     echo "Running locomo_answer_networkx.py with depth $depth"
#     # CUDA_VISIBLE_DEVICES=0 python script/locomo_answer.py \
#     #     --ExtractMethod "$ExtractMethod" \
#     #     --UseEmbeddingFindNode "$UseEmbeddingFindNode" \
#     #     --UseRuleMethodFindNode "$UseRuleMethodFindNode" \
#     #     --GraphExploreDepth "$depth" \
#     #     --SelectMethod "$SelectMethod" \
#     #     --RoundNum "$RoundNum" \
#     #     --FilePath "$FilePath"
    
#     # if [ $? -ne 0 ]; then
#     #     echo "Error running locomo_answer.py for depth $depth"
#     #     exit 1
#     # fi

#     echo "Running locomo_eval.py for depth $depth..."
#     python script/locomo_eval.py --lib "$LIB" --version "$VERSION" --workers "$WORKERS" --num_runs 3 --FilePath "$FilePath" --RoundNum "$RoundNum"
#     if [ $? -ne 0 ]; then
#         echo "Error running locomo_eval.py for depth $depth"
#         exit 1
#     fi

#     echo "Running locomo_metric.py for depth $depth..."
#     python script/locomo_metric.py --lib "$LIB" --version "$VERSION" --FilePath "$FilePath" --RoundNum "$RoundNum"
#     if [ $? -ne 0 ]; then
#         echo "Error running locomo_metric.py for depth $depth"
#         exit 1
#     fi
    
#     echo "Completed processing depth: $depth"
#     echo ""
# done

# echo "All depths processed successfully!"