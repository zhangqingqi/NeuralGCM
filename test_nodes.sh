#!/bin/bash
# Test which nodes have /stage access
# Uses timeout to prevent hanging and explicitly requests 0 GPUs for testing

test_dir="/net/projects/risi-group/qingqi"

echo "Testing which nodes have /stage/ access..."
echo "Note: Testing without GPU allocation, 45-second timeout per node"
echo "=========================================="

# Get list of all nodes from sinfo
nodes=$(sinfo -N -h -o "%N" | sort -u)

working_nodes=()
failed_nodes=()

for node in $nodes; do
    echo -n "Testing $node... "
    # Use timeout to prevent hanging, explicitly request 0 GPUs, limit to 1 minute SLURM time
    result=$(timeout 45s srun -p general -w $node --gres=gpu:0 --time=0:01:00 bash -c "ls $test_dir >/dev/null 2>&1 && echo 'YES' || echo 'NO'" 2>/dev/null)
    exit_code=$?

    if [[ "$result" == "YES" ]]; then
        echo "✓ Can access $test_dir"
        working_nodes+=($node)
    elif [[ $exit_code -eq 124 ]]; then
        echo "⏱ Timeout (no response)"
        failed_nodes+=($node)
    else
        echo "✗ Cannot access working directory"
        failed_nodes+=($node)
    fi
done

echo ""
echo "=========================================="
echo "SUMMARY:"
echo "=========================================="
echo "Nodes WITH access to $test_dir (${#working_nodes[@]}):"
echo "  ${working_nodes[@]}"
echo ""
echo "Nodes WITHOUT access (${#failed_nodes[@]}):"
echo "  ${failed_nodes[@]}"
echo ""
if [ ${#working_nodes[@]} -gt 0 ]; then
    echo "Add this to your sbatch scripts:"
    echo "#SBATCH --nodelist=${working_nodes[@]// /,}"
    echo ""
    echo "Or exclude the bad nodes:"
    echo "#SBATCH --exclude=${failed_nodes[@]// /,}"
fi

