# Module 7 demo: running the Iris API on Kubernetes

Uses Docker Desktop's built-in Kubernetes (Settings → Kubernetes → Enable) and the
`iris-api:1.0` image from Module 6. Run every command from `~/mlops-project`.

Manifests in `k8s/`:

| File | Object | Slide topic |
|---|---|---|
| `00-namespace.yaml` | Namespace `mlops-demo` | keeps the demo isolated |
| `01-configmap.yaml` | ConfigMap | 7.2 ConfigMaps |
| `02-secret.yaml` | Secret | 7.2 Secrets |
| `03-deployment.yaml` | Deployment (3 replicas, probes, resources) | 7.2 Pods, Deployments, ReplicaSets |
| `04-service.yaml` | Service (ClusterIP) | 7.2 Services |
| `05-storage.yaml` | PVC + Deployment serving the model from it | 7.3 Volumes, PV, PVC |

## 0. Check the cluster and the image

```bash
kubectl config use-context docker-desktop
kubectl get nodes                       # 1 node, Ready
kubectl get pods -n kube-system         # control-plane components run as Pods
docker build -t iris-api:1.0 .          # skip if the image already exists
```

## 1. Deploy everything

```bash
kubectl apply -f k8s/
kubectl config set-context --current --namespace=mlops-demo   # so -n isn't needed below
kubectl get all
```

`get all` shows the chain **Deployment → ReplicaSet → 3 Pods**, plus the Service.

## 2. Pods

```bash
kubectl get pods -o wide                # Pod IPs: each Pod has its own
kubectl describe pod <pod-name>         # events, probes, limits, env sources
kubectl logs <pod-name>                 # gunicorn log
kubectl exec -it <pod-name> -- bash     # shell inside the container
```

## 3. Service: one stable address

Pod IPs change whenever a Pod is replaced; the Service name doesn't.

```bash
kubectl get svc iris-api
kubectl get endpointslices              # the Pod IPs behind the Service
kubectl port-forward svc/iris-api 8090:80
```

In a second terminal:

```bash
curl localhost:8090/health
curl -X POST localhost:8090/predict \
  -H "Content-Type: application/json" \
  -d '{"features": [[5.1, 3.5, 1.4, 0.2], [6.2, 3.4, 5.4, 2.3]]}'
# {"predictions":[0,2]}
```

(Port 8080 is used by Airflow on this Mac, so the demo uses 8090.)

## 4. Self-healing (ReplicaSet)

```bash
kubectl get pods -w                     # leave running in one terminal
kubectl delete pod <pod-name>           # in another: a new Pod replaces it
kubectl get rs                          # DESIRED 3, CURRENT 3
```

## 5. Scaling

```bash
kubectl scale deployment iris-api --replicas=5
kubectl get pods
kubectl scale deployment iris-api --replicas=3
```

## 6. Rolling update and rollback

```bash
kubectl set env deployment/iris-api LOG_LEVEL=debug   # changes the Pod template
kubectl rollout status deployment/iris-api            # Pods replaced one by one
kubectl rollout history deployment/iris-api
kubectl rollout undo deployment/iris-api
```

`rollout undo` prints a warning that the Deployment was "previously managed with
kubectl apply". That's a good teaching moment: the YAML files in git are the source
of truth, so in practice you roll back by applying the previous version of the file.

## 7. ConfigMap and Secret

```bash
kubectl get configmap iris-api-config -o yaml
kubectl exec deploy/iris-api -- env | grep -E "WEB_CONCURRENCY|LOG_LEVEL|API_KEY"

kubectl get secret iris-api-secret -o jsonpath='{.data.API_KEY}'; echo         # base64
kubectl get secret iris-api-secret -o jsonpath='{.data.API_KEY}' | base64 -d; echo  # anyone can decode it
```

Point out: Secrets are **encoded, not encrypted**. Restrict access with RBAC and
don't commit real secrets to git.

Change config: edit `k8s/01-configmap.yaml` (e.g. `WEB_CONCURRENCY: "4"`), then

```bash
kubectl apply -f k8s/01-configmap.yaml
kubectl rollout restart deployment/iris-api           # env vars are read at start-up
```

## 8. Storage: PersistentVolumeClaim

```bash
kubectl get pvc                         # models-pvc: Bound
kubectl get pv                          # the PV created automatically for it
kubectl get storageclass                # hostpath (default on Docker Desktop)
kubectl logs deploy/iris-api-pvc -c seed-model   # init container copied the model in
```

Show that data survives the Pod:

```bash
kubectl exec deploy/iris-api-pvc -- sh -c 'echo "model v2 notes" > /models/NOTE.txt'
kubectl delete pod -l app=iris-api-pvc  # Deployment creates a new Pod
kubectl exec deploy/iris-api-pvc -- cat /models/NOTE.txt   # still there
```

Swap in a new model without rebuilding the image:

```bash
python train.py
kubectl cp models/model.joblib "$(kubectl get pod -l app=iris-api-pvc -o name | cut -d/ -f2)":/models/model.joblib -c api
kubectl rollout restart deployment/iris-api-pvc
```

## Clean up

```bash
kubectl delete namespace mlops-demo     # removes every object, including the PVC
kubectl config set-context --current --namespace=default
```
