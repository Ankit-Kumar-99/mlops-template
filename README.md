## **Accelerate MLOps on Databricks with Production-Ready Templates**  
**Mlops templates for Databricks** is your ultimate template for building enterprise-grade ML pipelines **Optimized for Databricks**. This Cookiecutter-powered template streamlines development, deployment, and management of machine learning workflows, with the flexibility to integrate with any CI/CD platform, including GitHub Actions, Azure DevOps, GitLab CI/CD, Bitbucket Pipelines, Jenkins, and CircleCI.

## **Why This Directory Structure? How It Standardizes Development and Deployment**
- We follow a **Python module–like folder** structure at the root of the repository, where all ML-related code resides. This promotes a clean, modular design that enhances reusability and maintainability.
- When using **Databricks Repos**, the root of the Git repository is automatically added to `PYTHONPATH`. This effectively turns the root folder into a **Python package**, allowing code to be **imported and reused** like a standard module.
- Each **Python script** includes an **entrypoint** and a `__main__` guard, enabling scripts to be **executed independently**. This supports both **development** within Databricks Repos and smooth **workflow deployment**.
- A central `run.py` is maintained at the root. This acts as the **entrypoint for all workflows**. You **invoke** it by **passing** the desired function name as a **parameter**. (Refer to usage examples in the `resources/` folder of any sample branch.)
- A central `config.yml` at the root holds all project configurations. A **helper function** inside the `utils` folder allows you to load this config from anywhere in the codebase — so you **never have to worry** about the file path.
- A `requirements.txt` is included at the root. A helper function, triggered before deployment, reads this file and adds the listed packages to the **task dependencies** automatically.

## **Why Choose This Template?**  
🚀 **Databricks-Optimized Workflows**: Pre-built pipelines integrate flawlessly with Databricks clusters, DBFS, and MLflow tracking – **no more infrastructure wrestling**.  
📈 **End-to-End Databricks MLOps**: From ingestion to deployment, our templates enforce best practices for **reproducible, scalable ML on Databricks**.  
🔌 **Built for Databricks Ecosystem**: Leverage native integrations with MLflow, Ray for automated experiment tracking, parallel training.   
⚙️ **Reusability** via modular code and configuration.  
📦 **CI/CD-ready structure** that can be extended with Azure DevOps, GitLab CI or Jenkins.   
💻 **Standardized project structure** designed for seamless use with Databricks Repos, enabling rapid development and collaborative workflows

## **Key Features for Databricks Environments**  
- **Databricks-Centric CI/CD**: Pre-configured GitHub Actions jobs for Databricks cluster deployment, model staging, and pipeline orchestration.  
- **MLflow + Databricks Tracking**: Automatic experiment logging to your Databricks workspace with centralized model registry.  
- **Drift Detection Module**: Built-in support for detecting data drift, which you can integrate into your evaluation or deployment pipelines on Databricks as needed.


 

## Types of Templates Provided
This template supports multiple project types, each of which can be scaffolded using the Cookiecutter-based CLI and comes with a complete project structure, configuration, and pipeline:

### Classification MLOps Template
A comprehensive template tailored for supervised learning problems such as churn prediction. It streamlines the full ML workflow—from data ingestion and feature engineering to training, evaluation, and CI/CD integration—ensuring fast,detecting datadrift, reliable model deployment.   
📂 Sample Branch: classification_v1

### Time Series Forecasting MLOps Template
This template is built to support time series modeling workflows, including temporal data handling, parallel training (e.g., with Ray or joblib),detecting datadrift, model comparison, and MLflow integration. It provides a robust foundation for scalable and reproducible forecasting solutions.  
📂 Sample Branch: timeseries_v1

### Basic MLOps Template
A lightweight, extensible starting point for teams looking to customize their MLOps workflows from the ground up. It includes a clean project skeleton, modular execution flow, and ready-to-integrate components like MLflow and CI/CD tooling.   
📂 Default Branch: main

---
## 🚀 Getting Started
#### Step 1: Install Cookiecutter
First, make sure Cookiecutter is installed. Open your terminal and run the following command to install it via pip:

```sh
pip install cookiecutter==2.6.0
```
#### Step 2: Obtain the Template
Ensure you have access to the Cookiecutter template directory. You should either have the template directory on your local machine or have a URL where you can access it.

#### Step 3: Generate Your Project
Navigate to the parent directory where you want to create your new project. Use the following command to generate the project from the template. Replace /path/to/cookiecutter-template with the path to your template directory or the URL if using an online repository:

``` sh
cookiecutter /path/to/cookiecutter-template
```
#### Step 4: Select the Template
During the generation process, you will be prompted to select from the available templates: the basic template or the Time Series template. This option ensures you have the correct project setup based on your requirements.

#### Step 5: Enter the Required Values
After selecting the template, you will be prompted to provide several values to configure your project. The required values include:

- **project_name:**  Enter the name of your project.
- **host:** Enter the host information.
- **policy_id:** Enter policy id

For example:

```sh
project_name [enter name]: my_project
host [enter host]: my_host.example.com
policy_id [enter policy id]: "001***AB*****"
```
#### Step 6: Verify Project Creation
Once you've provided the necessary values, Cookiecutter will generate a new project directory with the specified project_name. Check the generated directory to ensure it matches your specifications and contains the expected files and structure.

#### Example Walkthrough
Here's an example of the entire process:

1. Install Cookiecutter:
```sh
pip install cookiecutter
```
2. Navigate to the desired parent directory:
``` sh
cd /path/to/parent-directory
```
3. Generate the project from the template:
``` sh
cookiecutter /path/to/cookiecutter-template
```
4. Select the template and enter the required values when prompted:
``` less
Select template:
1 - Basic ML template
2 - Time Series ML template
3 - Classification ML template
Choose from 1 or 2 or 3 [1]: 1

project_name [enter name]: my_project
host [enter host]: my_host.example.com
policy_id [enter policy id]: "001***AB*****"
```
5. Verify the created project directory:
```sh
cd my_project
ls
```
Check the structure and contents of the generated project directory to ensure everything is set up as expected.

---
## 🔐 Authentication in CI/CD (Databricks)

To authenticate Databricks CLI in GitHub Actions, you can use either:

### ✅ Option 1: Personal Access Token (PAT)

This is already configured in your CI/CD pipeline:

```yaml
env:
  DATABRICKS_HOST: "{{ '{{' }} secrets.DBR_HOST {{ '}}' }}"
  DATABRICKS_TOKEN: "{{ '{{' }} secrets.DBR_PAT {{ '}}' }}"
```

🔐 Add the following GitHub Secrets in your repository:

- **DBR_HOST:** Your Databricks workspace URL (e.g., `https://<workspace>.databricks.com`)
- **DBR_PAT:** A Personal Access Token generated from your Databricks account.

### 🔐 Option 2: Service Principal Authentication (Recommended for Prod)

To authenticate using a service principal, follow these steps:

#### 🛠️ Step 1: Register the Service Principal (App Registration)

1. Go to **Azure Portal** → **Azure Active Directory** → **App registrations**.
2. Click **"New registration"**.
3. Fill in:
   - **Name**: `ci-cd-deploy`
   - **Supported account types**: *Accounts in this organizational directory only*
4. Click **Register**.

#### 🔐 Step 2: Create a Client Secret

1. After registration, go to **Certificates & secrets**.
2. Click **"New client secret"**.
3. Add a description and choose an expiration (e.g., 6 or 12 months).
4. Click **Add**.
5. ⚠️ **Copy the value immediately** or store it securely in **Azure Key Vault**.

#### 🧾 Step 3: Assign Azure Role Permissions

To allow this service principal to deploy to Databricks and access Azure resources:

1. Go to the **Resource Group** (or **Subscription**) that contains the Databricks workspace.
2. Click **Access control (IAM)** → **Add role assignment**.
3. Select:
   - **Role**: `Contributor`
   - **Assign access to**: *User, group, or service principal*
   - **Select**: Choose your service principal (`ci-cd-deploy`)
4. Click **Review + assign**.

#### 🧑‍💼 Step 4: Add Service Principal to Databricks Workspace

To give the service principal access inside Databricks:

1. Go to **Databricks Admin Console** → **User Management**.
2. Click **Add User** → Enter the **Application (Client) ID** of your service principal.
3. Assign necessary roles in Databricks:
   - Workspace admin (if needed)
   - Repo access
   - Job permissions

#### ⚙️ Step 5: Store Secrets in GitHub

In your GitHub repo, add the following secrets:

| Secret Name          | Description                     |
|----------------------|---------------------------------|
| DBR_HOST             | Databricks workspace URL       |
| DBR_CLIENT_ID        | Service Principal Client ID    |
| DBR_CLIENT_SECRET    | Service Principal Secret       |
| DBR_TENANT_ID        | Azure Tenant ID                |

#### Step 6: Modify the GitHub Action

Update the environment variables in your CI/CD YAML:

```yaml
env:
  DATABRICKS_HOST: "{{ '{{' }} secrets.DBR_HOST {{ '}}' }}"
  DATABRICKS_CLIENT_ID: "{{ '{{' }} secrets.DBR_CLIENT_ID {{ '}}' }}"
  DATABRICKS_CLIENT_SECRET: "{{ '{{' }} secrets.DBR_CLIENT_SECRET {{ '}}' }}"
  DATABRICKS_TENANT_ID: "{{ '{{' }} secrets.DATABRICKS_TENANT_ID {{ '}}' }}"
```

And authenticate in the Deploy Databricks Bundle step using:

```bash
databricks auth login --client-id "$DATABRICKS_CLIENT_ID" \
                      --client-secret "$DATABRICKS_CLIENT_SECRET" \
                      --host "$DATABRICKS_HOST" \
                      --azure-tenant-id "$DATABRICKS_TENANT_ID"
```

Replace this step:

```yaml
run: databricks bundle deploy -t $databricks_bundle_env
```

With:

```yaml
- name: Login with Service Principal
  run: |
    databricks auth login --client-id "$DATABRICKS_CLIENT_ID" \
                          --client-secret "$DATABRICKS_CLIENT_SECRET" \
                          --host "$DATABRICKS_HOST" \
                          --azure-tenant-id "$DATABRICKS_TENANT_ID"

- name: Deploy Databricks Bundle
  run: databricks bundle deploy -t $databricks_bundle_env
```

---
