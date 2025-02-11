echo "Now start numerical verification"
start=$(date "+%s")

for d in {5..6}
do
    python IRSA.py $d 40
    python D-fold-ALOHA.py $d 40
done
#python IRSA_Liva.py 40


now=$(date "+%s")
time=$((now-start))

echo "The verification has done!"
echo "time used: $time seconds"
