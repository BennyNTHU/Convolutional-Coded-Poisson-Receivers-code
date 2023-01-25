echo "Now start numerical verification"
start=$(date "+%s")

for d in {3..6}
do
    python IRSA.py $d 40
    python D-fold-ALOHA.py $d 40
done


now=$(date "+%s")
time=$((now-start))

echo "The verification has done!"
echo "time used: $time seconds"