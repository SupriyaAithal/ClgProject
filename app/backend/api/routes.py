from flask import Flask, send_file, Blueprint, render_template, jsonify, request, current_app, abort, session, redirect, url_for, flash
import os
import json
import time
from pyvis.network import Network
import xml.etree.ElementTree as ET
import xml.dom.minidom
import numpy as np
from collections import defaultdict, deque
import threading
from flask_cors import CORS
import logging

# Better if put config file to integrate the RAG or not.
import llm_rag_pipeline # All function for LLM-RAG
from llm_io import * # All function for LLM only function


logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))  # Move up one directory
MODEL_DIR = os.path.join(BASE_DIR, "data", "network_models")
GENIE_CONVERSION_DIR = 'data/genie_conversion'

# Ensure the model directory exists
if not os.path.exists(MODEL_DIR):
    os.makedirs(MODEL_DIR, exist_ok=True)

# Global variable to store the current model file path
default_model_name = 'default_model'
network_data_path = os.path.join(MODEL_DIR, default_model_name)
genie_data_path = os.path.join(GENIE_CONVERSION_DIR, f'{default_model_name}.xdsl')
node_type_path = "data/relationships.json"
prompt_list_file_path = "data/prompts_list.json"
FEEDBACK_FILE = "logs/feedback_data.json"
INTERACTION_LOG_FILE = "logs/interaction_logs.json"
log_buffer = []  # Buffer to store logs temporarily
flush_interval = 60  # Time interval in seconds to flush the logs to the file

color_map = {
    "Root Node": "#FFFFFF",        # green
    "Conditions": "#26ff00",        # green
    "Risk Factor": "#26ff00",        # green
    "Signs": "#debc23",              # dark yellow
    "Symptoms": "#ffd000",           # light yellow
    "Diagnostics": "#F6FF00",   # yellow
    "Pathogenesis": "#7d3e00",       # brown
    "Comorbidities": "#bf5513",      # dark brown
    "Complications": "#bf4413",      # light brown
    "Treatment": "#f578ae",          # pink
    "Prognosis": "#808080",          # gray
    "Diseases Classification": "#A52A2A",  # brown
    "Patient Preferences": "#FFB6C1",# light pink
    "Staging": "#bf2d13",            # magenta
    "Condition": "#FFFFFF",         # white
    "Quality of Life": "#146e00",    
}

true_json_structure = {
            "id": "",
            "name": "",
            "node_type": "",
            "description": "",
            "cpd": {
                "state_labels": ["present", "absent"],
                "parents": [],
                "parents_state_amount": [],
                "probabilities_values": []
            },
            "x": 0,
            "y": 0,
            "color": "#FFFFFF"
        }

def create_routes():
    routes = Blueprint('routes', __name__)
    CORS(routes)  # Apply CORS to all routes inside this blueprint

    def load_network_data():
        if 'model_name' not in session:
            session['model_name'] = default_model_name

        with open(f"{os.path.join(MODEL_DIR, session['model_name'])}.json", 'r') as f:
            return json.load(f)

    def save_network_data(network_data):
        with open(f"{os.path.join(MODEL_DIR, session['model_name'])}.json", 'w') as f:
            json.dump(network_data, f, indent=4)

    def load_prompt_list_data():
        if os.path.exists(prompt_list_file_path):
            with open(prompt_list_file_path, 'r') as file:
                return json.load(file)
        else:
            return {"prompts": []}

    def save_prompt_list_data(data):
        with open(prompt_list_file_path, 'w') as file:
            json.dump(data, file, indent=4)

    # @routes.route('/')
    # def index():
    #     if 'username' not in session:
    #         # return redirect(url_for('auth_bp.login'))
    #         return jsonify({"success": False, "message": "Unauthorized"}), 401

    #     net = Network(width='100%', height='1000px', bgcolor='#222222', font_color='white', directed=True)

    #     network_data = load_network_data()

    #     for node in network_data['nodes']:
    #         node_id = node['id']
    #         node_name = node['name']
    #         node_type = node['node_type']
    #         node_description = node['description']
    #         color = color_map.get(node_type, 'grey')
    #         short_labels = node['cpd'].get('state_labels', [])
    #         all_labels = ', '.join(short_labels) if short_labels else node_id
    #         x = node.get('x')
    #         y = node.get('y')
    #         net.add_node(node_id, label=f'{node_id} - {node_name}', color=color, name=node_name, 
    #                      all_labels=all_labels, type=node_type, description=node_description, x=x, y=y)
        
    #     for edge in network_data['edges']:
    #         net.add_edge(edge[0], edge[1])

    #     # Enable physics and configure for flexible dragging
    #     net.repulsion(node_distance=200, central_gravity=0.3, spring_length=200, spring_strength=0.05)

    #     net.set_options("""
    #     var options = {
    #         "physics": {
    #             "enabled": false,
    #             "solver": "barnesHut",
    #             "stabilization": {
    #                 "enabled": true,
    #                 "fit": true
    #             }
    #         },
    #         "interaction": {
    #             "multiselect": true,
    #             "selectable": true,
    #             "dragNodes": true,
    #             "dragView": true,
    #             "zoomView": true,
    #             "navigationButtons": true
    #         },
    #         "edges": {
    #             "color": {
    #                 "inherit": true
    #             },
    #             "smooth": {
    #                 "type": "continuous"
    #             }
    #         },
    #         "nodes": {
    #             "fixed": {
    #                 "x": false,
    #                 "y": false
    #             },
    #             "shape": "dot",
    #             "size": 10,
    #             "borderWidth": 0,        
    #             "font": {
    #                 "size": 6,
    #                 "align": "middle"
    #             }
    #         }
    #     }
    #     """)

    #     # "layout": {
    #     #         "hierarchical": {
    #     #             "enabled": true,
    #     #             "direction": "UD", 
    #     #             "sortMethod": "directed"
    #     #         }
    #     #     },

    #     net.save_graph(f'templates/models/{session["model_name"]}.html')
    #     # inject_custom_js('templates/network_without_js.html', 'templates/network.html')
    #     # return render_template('index.html', model_name=f'/models/{session["model_name"]}.html', username=session['username'])
    #     return jsonify({
    #     "success": True,
    #     "message": "User authenticated",
    #     "username": session['username'],
    #     "model_url": f'/models/{session["model_name"]}.html'
    #     }), 200
    
    # @routes.route('/get_node_information', methods=['GET'])
    # def get_node_information():
    #     with open(node_type_path, 'r') as f:
    #         return jsonify(json.load(f))

    @routes.route('/health')
    def health_check():
        return jsonify({
            'status': 'healthy',
            'message': 'Backend API is running',
            'version': '1.0.0'
        })

    @routes.route('/get-logs')
    def get_logs():
        with open('logs/flask.log', 'r') as f:
            logs = f.readlines()
        logs.reverse()  # Reverse the order to show the latest logs first
        return jsonify({'logs': logs})

    @routes.route('/log-message', methods=['POST'])
    def log_message():
        message = request.json.get('message')
        # llm_io_logger.info(message)
        return jsonify({'status': 'Message logged successfully'})

    # @routes.route('/remove_node', methods=['POST'])
    # def remove_node():
    #     node_id = request.json.get('node_id')
    #     # Load current network data from JSON file
    #     network_data = load_network_data()

    #     # Ensure nodes and edges structures exist
    #     if 'nodes' not in network_data:
    #         network_data['nodes'] = []
    #     if 'edges' not in network_data:
    #         network_data['edges'] = []

    #     # Remove the node from the network_data
    #     network_data['nodes'] = [node for node in network_data['nodes'] if node['id'] != node_id]

    #     # Remove edges associated with the node in the network_data
    #     network_data['edges'] = [edge for edge in network_data['edges'] if edge[0] != node_id and edge[1] != node_id]

    #     # Save the updated network data back to JSON file
    #     save_network_data(network_data)
        
    #     # llm_io_logger.info(f'status: Node {node_id} removed successfully')
    #     return jsonify({'status': f'Node {node_id} removed successfully'})

    # @routes.route('/add_node', methods=['POST'])
    # def add_node():
    #     data = request.json
    #     node_id = data['node_id']
    #     node_name = data['node_name']
    #     node_type = data['node_type']
    #     cpd_data = data.get('cpd', {})
    #     parents = data.get('parents', [])
    #     parents_state = data.get('parents_state', [])
    #     description = data.get('description', '')
    #     x = data.get('x')
    #     y = data.get('y')
    #     state_labels = cpd_data.get('state_labels', ["present", "absent"])
        
    #     network_data = load_network_data()

    #     if 'nodes' not in network_data:
    #         network_data['nodes'] = []
    #     if 'edges' not in network_data:
    #         network_data['edges'] = []

    #     new_node = {
    #         "id": node_id,
    #         "name": node_name,
    #         "node_type": node_type,
    #         "description": description,
    #         "cpd": {
    #             "state_labels": state_labels,
    #             "state_labels_description": state_labels,
    #             "parents": [],
    #             "parents_state_amount": [],
    #             "probabilities_values": [],

    #         },
    #         "x": x,
    #         "y": y,
    #         "color": color_map[node_type]
    #     }

    #     network_data['nodes'].append(new_node)

    #     save_network_data(network_data)

    #     # llm_io_logger.info(f'Node {node_id} added successfully')
    #     return jsonify({'status': f'Node {node_id} added successfully'})

    # @routes.route('/add_edge', methods=['POST'])
    # def add_edge():
    #     data = request.json
    #     source_node = data['source_node']
    #     target_node = data['target_node']
        
    #     # Load current network data from JSON file
    #     network_data = load_network_data()
        
    #     # Add the edge to the network_data
    #     network_data['edges'].append([source_node, target_node])
        
    #     # Save the updated network data back to JSON file
    #     save_network_data(network_data)
        
    #     # llm_io_logger.info(f'status: Edge from {source_node} to {target_node} added successfully')
    #     return jsonify({'success': f'Edge from {source_node} to {target_node} added successfully'})

    # @routes.route('/delete_edge', methods=['POST'])
    # def delete_edge():
    #     data = request.json
    #     source_node = data.get('source_node')
    #     target_node = data.get('target_node')
    #     network_data = load_network_data()

    #     # Basic validation
    #     if not source_node or not target_node:
    #         return jsonify({"success": False, "error": "Invalid nodes provided."}), 400

    #     # Remove the edge if it exists
    #     edge = [source_node, target_node]
    #     if edge in network_data['edges']:
    #         network_data['edges'].remove(edge)
    #         save_network_data(network_data)
    #         return jsonify({'success': 'Edge deleted successfully.'}), 200
    #     else:
    #         return jsonify({"message": "Error: Edge not found."}), 404

    # @routes.route('/update-edge', methods=['POST'])
    # def update_edge():
    #     data = request.json
    #     edge_id = data.get('edge_id')
    #     from_node = data.get('from')
    #     to_node = data.get('to')

    #     # Load network data
    #     network_data = load_network_data()

    #     # Update the edge in the JSON
    #     for edge in network_data['edges']:
    #         if edge[0] == edge_id or edge[1] == edge_id:
    #             edge[0] = from_node
    #             edge[1] = to_node
    #             break

    #     # Save the updated network data
    #     save_network_data(network_data)

    #     return jsonify({'message': 'Edge updated successfully.'}), 200

    # @routes.route('/nodes/<node_id>', methods=['PUT'])
    # def update_node(node_id):
    #     updated_node = request.json  # Get the updated node data from the request body
    #     network_data = load_network_data()
    #     nodes = network_data.get('nodes', [])

    #     # Find the node with the matching ID and update it
    #     for i, node in enumerate(nodes):
    #         if node['id'] == node_id:
    #             nodes[i] = updated_node
    #             break
    #     else:
    #         return jsonify({"error": "Node not found"}), 404

    #     # Save the updated data back to the JSON file
    #     network_data['nodes'] = nodes
    #     save_network_data(network_data)

    #     return jsonify({"message": "Node updated successfully"}), 200
    
    # @routes.route('/nodes/state/<node_id>', methods=['PUT'])
    # def update_node_states(node_id):
    #      # Get the updated data from the request body
    #     extracted_data = request.json
    #     # Load the current network data
    #     network_data = load_network_data()

    #     # Find the node with the specified ID
    #     nodes = network_data.get('nodes', [])
    #     node = next((node for node in nodes if node['id'] == node_id), None)

    #     if not node:
    #         return jsonify({"error": "Node not found"}), 404
        
    #     state_labels = []
    #     state_labels_description = []
    #     for data in extracted_data:
    #         state_labels.append(data['title'])
    #         state_labels_description.append(data['description'])

    #     # Update the node's CPD (Conditional Probability Distribution) fields
    #     node['cpd']['state_labels'] = state_labels
    #     node['cpd']['state_labels_description'] = state_labels_description

    #     # Save the updated network data back to the JSON file
    #     save_network_data(network_data)

    #     return jsonify({"message": "Node updated successfully"}), 200

    @routes.route('/llm_query', methods=['POST'])
    def llm_query():
        data = request.json
        prompt_id = data.get('prompt_id')
        prompt_text = data.get('prompt_text')
        # prompt_text = format_prompt_using_openai_guidelines(prompt_text)
        llm_no_rag_response = query_llm(prompt_text)
        logger.debug("LLM response is: ", llm_no_rag_response)

        return jsonify(llm_no_rag_response)
    
    @routes.route('/rag_llm_query', methods=['POST'])
    def rag_llm_query():
        data = request.json
        prompt_text = data.get('prompt_text')
        llm_rag_response = llm_rag_pipeline.run_rag_pipeline(query=prompt_text)
        
        return jsonify(llm_rag_response)
    
    @routes.route('/llm_query_for_state_elicitation', methods=['POST'])
    def llm_query_for_state_elicitation():
        data = request.json
        prompt_text = data.get('prompt_text')
        # prompt_text = format_prompt_using_openai_guidelines(prompt_text)
        # llm_rag_response = query_rag_pipeline(prompt_text)
        llm_no_rag_response = query_llm_for_state_elicitation(prompt_text)
        print(llm_no_rag_response)

        return jsonify(llm_no_rag_response)
    
    @routes.route('/llm_query_for_relationship_elicitation', methods=['POST'])
    def llm_query_for_relationship_elicitation():
        data = request.json
        prompt_text = data.get('prompt_text')
        # prompt_text = format_prompt_using_openai_guidelines(prompt_text)
        # llm_rag_response = query_rag_pipeline(prompt_text)
        llm_no_rag_response = query_llm_for_relationship_elicitation(prompt_text)
        # print(llm_no_rag_response)

        return jsonify(llm_no_rag_response)
    
    @routes.route('/rag_llm_query_relationship_elicitation', methods=['POST'])
    def rag_llm_query_relationship_elicitation():
        data = request.json
        prompt_text = data.get('prompt_text')
        llm_rag_response = llm_rag_pipeline.run_rag_pipeline(query=prompt_text)
        return jsonify(llm_rag_response)
    
    @routes.route('/get-latest-node-ids', methods=['GET'])
    def get_latest_node_id():
        network_data = load_network_data()
        nodes = network_data.get('nodes', [])
        
        if nodes:
            # Extract the highest numerical ID
            latest_id = max(int(node['id']) for node in nodes)
        else:
            latest_id = 0  # Start from 0 if no nodes exist

        return jsonify({"id": latest_id})
        
    @routes.route('/get-node-relations', methods=['GET'])
    def get_node_relations():
        node_relations_path = 'data/relationships.json'
        if os.path.exists(node_relations_path):
            with open(node_relations_path, 'r') as file:
                node_relations = json.load(file)
            return jsonify(node_relations)
        else:
            return jsonify({"error": "Node relations file not found"}), 404

    @routes.route('/expand_node', methods=['POST'])
    def expand_node():
        data = request.json
        output = data.get('output')
        clicked_node_id = data.get('clicked_node_id')
        relation_type = data.get('relation_type')
        related_node_type = data.get('related_node_type')
        x = data.get('x')
        y = data.get('y')
        

        # Get the latest node ID and prepare to increment it
        latest_id_response = get_latest_node_id()
        latest_id_json = latest_id_response.get_json()
        latest_id = latest_id_json.get('id', 0)  # Default to 0 if 'id' is not found

        # Load the existing network data from JSON
        network_data = load_network_data()

        # Update nodes and edges in both the model and network_data.json
        new_edges = []
        # Ensure it's a list
        if isinstance(output, list):
            # Process each object in the list
            for item in output:
                # Increment the ID for the new node
                latest_id = latest_id + 1

                # Add node to the network_data JSON structure
                new_node = {
                    "id": str(latest_id),
                    "name": item['title'],
                    "node_type": related_node_type,
                    "description": item['description'],
                    "cpd": {
                        "state_labels": [
                            "present",
                            "absent"
                        ],
                        "parents": [],
                        "parents_state_amount": [],
                        "probabilities_values": []
                    },
                    "x": x,
                    "y": y
                }
                

                network_data['nodes'].append(new_node)

                # Create edges based on the relation type
                if relation_type == 'parent':
                    # Create edge from extracted node to the clicked node
                    new_edges.append([str(latest_id), clicked_node_id])
                elif relation_type == 'child':
                    # Create edge from the clicked node to the extracted node
                    new_edges.append([clicked_node_id, str(latest_id)])

            # Update the edges in the network_data JSON structure
            network_data['edges'].extend(new_edges)

            # Save the updated network data back to the JSON file
            save_network_data(network_data)

            # Save the updated PyVis network to an HTML file
            # net.save_graph('templates/network.html')

            return jsonify({'message': 'Nodes and edges updated successfully.'}), 200
        
        return jsonify({'message': 'Failed to update nodes.'}), 500
        
    @routes.route('/prompts', methods=['POST'])
    def create_prompt():
        data = request.json
        prompts = load_prompt_list_data()

        new_prompt = {
            "id": str(len(prompts['prompts']) + 1),
            "name": data.get('name'),
            "description": data.get('description'),
            "type": data.get('type'),
            "prompt": data.get('prompt'),
        }
        prompts['prompts'].append(new_prompt)
        save_prompt_list_data(prompts)

        return jsonify({"success": True, "prompt": new_prompt}), 201

    @routes.route('/prompts/<prompt_id>', methods=['PUT'])
    def update_prompt(prompt_id):
        data = request.json
        prompts = load_prompt_list_data()

        for prompt in prompts['prompts']:
            if prompt['id'] == prompt_id:
                prompt['name'] = data.get('name', prompt['name'])
                prompt['description'] = data.get('description', prompt['description'])
                prompt['type'] = data.get('type', prompt['type'])
                prompt['prompt'] = data.get('prompt', prompt['prompt'])
                save_prompt_list_data(prompts)
                return jsonify({"success": True, "prompt": prompt}), 200

        return abort(404, description="Prompt not found")

    @routes.route('/prompts/<prompt_id>', methods=['DELETE'])
    def delete_prompt(prompt_id):
        prompts = load_prompt_list_data()

        new_prompts = [prompt for prompt in prompts['prompts'] if prompt['id'] != prompt_id]
        if len(new_prompts) == len(prompts['prompts']):
            return abort(404, description="Prompt not found")

        prompts['prompts'] = new_prompts
        save_prompt_list_data(prompts)
        return jsonify({"success": True}), 200

    @routes.route('/prompts', methods=['GET'])
    def get_prompts():
        prompts = load_prompt_list_data()
        return jsonify(prompts), 200
    
    @routes.route('/nodes', methods=['GET'])
    def get_nodes():
        node_id = request.args.get('id')  # Get the node id from the query parameters
        
        network_data = load_network_data()
        nodes = network_data.get('nodes', [])

        if node_id:  # If an id is provided, find the specific node
            node = next((node for node in nodes if node['id'] == node_id), None)
            if node:
                return jsonify({"node": node})
            else:
                return jsonify({"error": "Node not found"}), 404
        else:  # If no id is provided, return all nodes
            return jsonify({"nodes": nodes})
    
    @routes.route('/save_node_positions', methods=['POST'])
    def save_node_positions():
        positions = request.json
        
        
        # Load the current network data
        network_data = load_network_data()
        
        # Update node positions in the network data
        for node in network_data['nodes']:
            node_id = node['id']
            if node_id in positions:
                node['x'] = positions[node_id]['x']
                node['y'] = positions[node_id]['y']
        
        # Save the updated network data
        save_network_data(network_data)

        return jsonify({"success": True})
    
    # @routes.route('/get_available_models', methods=['GET'])
    # def get_available_models():
    #     models = [f for f in os.listdir(MODEL_DIR) if f.endswith('.json')]
    #     return jsonify({"models": models})
    @routes.route('/get_available_models', methods=['GET'])
    def get_available_models():
        models = []
        for filename in os.listdir(MODEL_DIR):
            if filename.endswith('.json'):
                filepath = os.path.join(MODEL_DIR, filename)
                with open(filepath, 'r') as file:
                    data = json.load(file)

                models.append({
                    "name": filename.replace(".json", ""),
                    "dateModified": time.ctime(os.path.getmtime(filepath)),  # Convert timestamp to readable format
                    "nodeCount": len(data.get("nodes", []))
                })

        return jsonify(models)

    @routes.route('/add_new_model', methods=['POST'])
    def add_new_model():
        data = request.json
        model_name = data.get('model_name')
        
        if not model_name:
            return jsonify({"success": False, "error": "Model name is required."}), 400

        model_file = os.path.join(MODEL_DIR, model_name + '.json')

        if os.path.exists(model_file):
            return jsonify({"success": False, "error": "Model already exists."}), 400

        # Create a new empty model file
        with open(model_file, 'w') as f:
            json.dump({"nodes": [], "edges": []}, f)

        return jsonify({"success": True})

    @routes.route('/save_model', methods=['POST'])
    def save_model():
        data = request.json
        model_name = data.get("name")

        if not model_name:
            return jsonify({"success": False, "error": "Model name is required"}), 400

        filepath = os.path.join(MODEL_DIR, f"{model_name}.json")

        try:
            with open(filepath, 'w') as file:
                json.dump(data, file, indent=4)
            return jsonify({"success": True, "message": "Model saved successfully"})
        
        except Exception as e:
            return jsonify({"success": False, "error": str(e)}), 500



    @routes.route('/load_model', methods=['POST'])
    def load_model():
        data = request.json
        session['model_name'] = data.get('model_name')
        model_path = os.path.join(MODEL_DIR, f'{session["model_name"]}.json')
        if not os.path.exists(model_path):
            return jsonify({"success": False, "error": "Model not found."}), 404

        with open(model_path, 'r') as file:
            model_data = json.load(file)

        return jsonify({"success": True, "model": model_data}), 200
    
    @routes.route('/delete_model', methods=['POST'])
    def delete_model():
        data = request.json
        model_name = data.get('model_name')

        if not model_name:
            return jsonify({"success": False, "error": "Model name is required."}), 400

        model_file = os.path.join(MODEL_DIR, model_name + '.json')

        if not os.path.exists(model_file):
            return jsonify({"success": False, "error": "Model does not exist."}), 404

        # Delete the model file
        try:
            os.remove(model_file)
            session['model_name'] = default_model_name
            return jsonify({"success": True})
        except Exception as e:
            return jsonify({"success": False, "error": str(e)}), 500
        
    @routes.route('/edit_model', methods=['POST'])
    def edit_model():
        data = request.json
        old_model_name = data.get('old_model_name')
        new_model_name = data.get('new_model_name')

        if not old_model_name or not new_model_name:
            return jsonify({"success": False, "error": "Both old and new model names are required."}), 400

        old_model_file = os.path.join(MODEL_DIR, old_model_name + '.json')
        new_model_file = os.path.join(MODEL_DIR, new_model_name + '.json')

        if not os.path.exists(old_model_file):
            return jsonify({"success": False, "error": "Model does not exist."}), 404

        if os.path.exists(new_model_file):
            return jsonify({"success": False, "error": "A model with the new name already exists."}), 400

        # Rename the model file
        try:
            os.rename(old_model_file, new_model_file)
            session['model_name'] = new_model_name
            return jsonify({"success": True})
        except Exception as e:
            return jsonify({"success": False, "error": str(e)}), 500
              
    @routes.route('/download_current_network', methods=['GET'])
    def download_current_network():
        try:
            correct_json_structure()
            empty_cpd_fields()
            update_nodes_colors()
            update_states_labels()
            update_parents_from_edges()
            if(update_probabilities_values() == False):
                return jsonify({"error": "Too Many possible states. Try to reduce the parents states of some nodes."}), 404
            
            network_data = load_network_data()
            json_to_genie_xml(network_data)
            # Check if the current model file exists
            genie_data_path = os.path.join(GENIE_CONVERSION_DIR, f'{session["model_name"]}.xdsl')
            if os.path.exists(genie_data_path):
                # Send the file to the client
                return send_file(genie_data_path, as_attachment=True)
            else:
                return jsonify({"error": "Model file not found."}), 404
        except Exception as e:
            return str(e), 500

    def empty_cpd_fields():
        data = load_network_data()
        for node in data.get('nodes', []):
            node['cpd']['parents'] = []
            node['cpd']['parents_state_amount'] = []
            node['cpd']['probabilities_values'] = []
        print(f'emptying all node cpd fields')

        save_network_data(data)

        # Return the corrected JSON data
        return jsonify(data), 200
   
    # Function to ensure the JSON structure
    def correct_json_structure():
        try:
            # Get the JSON data from the request
            data = load_network_data()
            # Ensure each JSON object in the list adheres to the correct structure
            for node in data['nodes']:
                ensure_json_structure(node, true_json_structure)

            print(f'correcting json structure complete')
            save_network_data(data)

            # Return the corrected JSON data
            return jsonify(data), 200

        except Exception as e:
            return jsonify({"error": str(e)}), 500
    
    def ensure_json_structure(json_object, template):
        for key, value in template.items():
            if isinstance(value, dict):
                json_object[key] = ensure_json_structure(json_object.get(key, {}), value)
            else:
                json_object.setdefault(key, value)
        return json_object
    
    def update_nodes_colors():
        data = load_network_data()

        for node in data['nodes']:
            node_type = node.get("node_type")
            if node_type in color_map:
                node["color"] = color_map[node_type]
        print(f'correcting nodes color complete')
        save_network_data(data)
        return jsonify(data), 200
    
    def update_states_labels():
        data = load_network_data()
        nodes = data['nodes']

        for node in nodes:
            state_labels = node["cpd"].get("state_labels", [])
            if not state_labels:  # If state_labels is empty or not present
                node["cpd"]["state_labels"] = ["present", "absent"]
        print(f'correcting state_labels complete')
        save_network_data(data)
        return jsonify(data), 200
    
    # Update the nodes with parent-child relationships from edges
    def update_parents_from_edges():
        data = load_network_data()

        edges = data['edges']
        nodes = data['nodes']
        for edge in edges:
            parent_id, child_id = edge
            
            # Find parent and child nodes
            parent_node = find_node_by_id(nodes, parent_id)
            child_node = find_node_by_id(nodes, child_id)
            
            if parent_node and child_node:
                # Update the child's 'parents' and 'parents_state_amount' based on the parent node
                if parent_id not in child_node['cpd']['parents']:
                    child_node['cpd']['parents'].append(parent_id)
                    # Assuming parents_state_amount is the same as state_amount in the parent
                    child_node['cpd']['parents_state_amount'].append(len(parent_node['cpd']['state_labels']))
        print(f'correcting parents to edges complete')

        save_network_data(data)
        # Return the corrected JSON data
        return jsonify(data), 200

    # Helper function to find a node by id
    def find_node_by_id(nodes, node_id):
        return next((node for node in nodes if node['id'] == node_id), None)
    
    # Function to fill probabilities_values
    def update_probabilities_values():
        data = load_network_data()

        nodes = data['nodes']
        
        # Update all nodes in the list
        for node in nodes:
            state_amount = len(node["cpd"]["state_labels"])  # Ensure state_amount is an integer
            parents_state_amount = [int(x) if x != '' else 1 for x in node["cpd"]["parents_state_amount"]]
            
            # Calculate total number of parent combinations
            total_combinations = int(np.prod(parents_state_amount))  # Ensure the result is an integer

            if(total_combinations > 35000):
                print(f'too many states, aborting process to prevent process blockage and memory leakage.')
                return False
            
            # Fill the probabilities_values with uniform distributions
            probabilities = [[1.0 / state_amount] * state_amount for _ in range(total_combinations)]
            node["cpd"]["probabilities_values"] = probabilities
        print(f'updating uniform probability values')

        save_network_data(data)
        # Return the corrected JSON data
        return jsonify(data), 200

    def topological_sort(nodes):
        # Create a graph based on the parent-child relationships
        graph = defaultdict(list)
        in_degree = {node['id']: 0 for node in nodes}

        # Build the graph and count in-degrees
        for node in nodes:
            node_id = node['id']
            parents = node['cpd'].get('parents', [])
            for parent_id in parents:
                graph[parent_id].append(node_id)
                in_degree[node_id] += 1

        # Perform topological sort using Kahn's algorithm
        queue = deque([node_id for node_id, degree in in_degree.items() if degree == 0])
        sorted_nodes = []

        while queue:
            current_node_id = queue.popleft()
            sorted_nodes.append(next(node for node in nodes if node['id'] == current_node_id))

            for child_id in graph[current_node_id]:
                in_degree[child_id] -= 1
                if in_degree[child_id] == 0:
                    queue.append(child_id)

        return sorted_nodes
    
    def json_to_genie_xml(data):
        # some notes when trying to convert the JSON into Genie filetype
        # state, probabilities, extensions are mandatory
        # extensions should be all the styling like font, size, color, position. it is mandatory otherwise it wont show anything
        # id should be text with underscores if we use space
        # probabilities should be number of states (product of parent state)
        # example if states in node is 2, and it has 3 parents with state 2, 3, 2 then total probabilities would be 
        # 2 x (2 x 3 x 2) = 24, with the sequence of two probabilities should sum to 1 since the state is only 2.
        # if three state then, sequence of three probabilities should sum to 1
        # probabilities: 0.5 0.5 0.2 0.8 0.1 0.9 .............. (for two state)
        # probabilities: 0.1 0.2 0.7 0.3 0.1 0.6 0.5 0.4 0.1 .............. (for three state)
        # just found out today 19/8, max probabilities table cannot go beyond approximately 3 thousand variables
        sorted_nodes = topological_sort(data['nodes'])

        # Create the root element
        smile = ET.Element('smile', version="1.0", id=session['model_name'], numsamples="10000", discsamples="10000")
        nodes = ET.SubElement(smile, 'nodes')
        
        # Iterate over the nodes in the JSON data
        for node in sorted_nodes:
            node_id = node['id']
            node_name = node['name'].replace('-', '_').replace(' ', '_').replace('(', '').replace(')', '')  # Replace spaces with underscores and remove parentheses
            cpd_id = f"{node_name}_{node_id}"  # Concatenate id and name
            
            # Create the CPT element
            cpt = ET.SubElement(nodes, 'cpt', id=cpd_id)

            # Add states based on state_labels
            state_labels = node['cpd'].get('state_labels')
            if state_labels:
                for label in state_labels:
                    sanitized_label = label.replace('-', '_').replace(' ', '_').replace('-', '_').replace('(', '').replace(')', '').lower()  # Replace spaces with underscores and convert to lowercase
                    ET.SubElement(cpt, 'state', id=sanitized_label)

            # Add parents
            parents = node['cpd'].get('parents')
            if parents:
                parents_element = ET.SubElement(cpt, 'parents')
                parents_text = " ".join([f"{find_node_name_by_id(data['nodes'], p).replace('-', '_').replace(' ', '_').replace('(', '').replace(')', '')}_{p}" for p in parents])
                parents_element.text = parents_text

            # Add probabilities
            probabilities = node['cpd'].get('probabilities_values')
            if probabilities:
                probabilities_element = ET.SubElement(cpt, 'probabilities')
                probabilities_text = " ".join(" ".join(map(str, prob_set)) for prob_set in probabilities)
                probabilities_element.text = probabilities_text

        # Add the extensions element
        extensions = ET.SubElement(smile, 'extensions')
        genie = ET.SubElement(extensions, 'genie', version="1.0", app="GeNIe", name=session['model_name'])

        for node in sorted_nodes:
            node_id = node['id']
            node_name = node['name']
            color = node.get('color', '#FFFFFF')
            x = node.get('x', 0)
            y = node.get('y', 0)
            
            # Create the name, replacing spaces with underscores and concatenating id and name
            node_name = node['name'].replace('-', '_').replace(' ', '_').replace('(', '').replace(')', '')  # Replace spaces with underscores and remove parentheses
            cpd_id = f"{node_name.replace('-', '_').replace(' ', '_')}_{node_id}"  # Concatenate id and name
            full_name = f"{node_name}_{node_id}"  # Concatenate id and name
            
            # Calculate position based on x, y and the length of the name
            width = 50 + len(node_name) * 5
            height = 100 + len(node_name) * 5
            position_text = f"{x} {y} {x + width} {y + height}"
            
            # Create the node element in extensions
            node_element = ET.SubElement(genie, 'node', id=full_name)
            ET.SubElement(node_element, 'name').text = node_name
            ET.SubElement(node_element, 'interior', color=color.replace('#', ''))
            ET.SubElement(node_element, 'outline', color=color.replace('#', ''))
            ET.SubElement(node_element, 'font', color="000080", name="Arial", size="8")
            ET.SubElement(node_element, 'position').text = position_text

       # Convert the ElementTree to a string without adding the XML declaration
        rough_string = ET.tostring(smile, 'utf-8')

        # Use minidom to beautify the XML output
        reparsed = xml.dom.minidom.parseString(rough_string)
        pretty_xml_str = reparsed.toprettyxml(indent="  ")

        # Add the XML declaration with UTF-8 encoding at the top
        pretty_xml_str = '<?xml version="1.0" encoding="UTF-8"?>\n' + pretty_xml_str.split("?>", 1)[1]
        genie_data_path = os.path.join(GENIE_CONVERSION_DIR, f"{session['model_name']}.xdsl")
        # Write the XML string to the file
        with open(genie_data_path, 'w+', encoding='utf-8') as f:
            f.write(pretty_xml_str)

        return print(f"XML saved to {genie_data_path}")

    def find_node_name_by_id(nodes, node_id):
        for node in nodes:
            if node['id'] == node_id:
                return node['name']
        return ""
    
    @routes.route('/rephrase_and_expand_query', methods=['POST'])
    def rephrase_and_expand_query():
        query = request.json.get('query')
        result = query_llm_query_expansion(query)
        # result = run_rag_pipeline('test')
        print(result)
        return jsonify(result)
    
    @routes.route('/feedback-form')
    def feedback_form():
        # return render_template('feedback-form.html')
        return jsonify({
        "success": True,
        "message": "Feedback form endpoint is available.",
        "instructions": "Send POST request to /submit-feedback with JSON data."
        }), 200
    
    # Helper function to load feedback data from the JSON file
    def load_feedback_data():
        if os.path.exists(FEEDBACK_FILE):
            with open(FEEDBACK_FILE, 'r+') as file:
                return json.load(file)
        return []  # Return an empty list if the file doesn't exist

    # Helper function to save feedback data to the JSON file
    def save_feedback_data(data):
        with open(FEEDBACK_FILE, 'w+') as file:
            json.dump(data, file, indent=4)

    @routes.route('/submit-feedback', methods=['POST'])
    def submit_feedback():
        try:
            feedback_data = load_feedback_data()

            feedback_data.append(request.json)

            save_feedback_data(feedback_data)

            # Here you can save the data to a database, log it, or process it further

            # Send a response back to the client
            return jsonify({
                'status': 'success',
                'message': 'Thank you for your feedback!',
                'data': feedback_data
            })
        
        except Exception as e:
            return jsonify({
                'status': 'error',
                'message': str(e)
            }), 500
        
    # Helper function to load existing logs
    def load_interaction_logs():
        if os.path.exists(INTERACTION_LOG_FILE):
            with open(INTERACTION_LOG_FILE, 'r') as file:
                return json.load(file)
        return []

    # Helper function to save logs to the file
    def save_interaction_logs(data):
        with open(INTERACTION_LOG_FILE, 'w') as file:
            json.dump(data, file, indent=4)

    # API to log user interactions
    @routes.route('/log_interaction', methods=['POST'])
    def log_interaction():
        global log_buffer
        try:
             # Get interaction data from the request
            interaction_data = request.json

            # Add the new interaction to the log buffer
            log_buffer.append(interaction_data)

            # Return success response
            return jsonify({
                'status': 'success',
                'message': 'Interaction logged',
                'data': interaction_data
            })
        
        except Exception as e:
            return jsonify({
                'status': 'error',
                'message': str(e)
            }), 500
    
    # Function to flush logs from the buffer to the file (synchronous)
    def flush_logs():
        global log_buffer
        if log_buffer:  # Check if the buffer has any logs
            logs = load_interaction_logs()  # Load existing logs from the file
            logs.extend(log_buffer)  # Add buffered logs to the existing logs

            save_interaction_logs(logs)  # Save all logs back to the file
            log_buffer = []  # Clear the buffer after flushing

    # Vector Monitoring API Routes
    @routes.route('/api/vector-monitoring/real-time-data', methods=['GET'])
    def get_real_time_vector_data():
        """Get real-time vector indexing monitoring data."""
        try:
            # Import here to avoid circular imports
            import sys
            import os

            # Add AutoRAG to path
            AutoRAG_path = os.path.join(os.path.dirname(__file__), '..', '..', '..', 'AutoRAG')
            if AutoRAG_path not in sys.path:
                sys.path.append(AutoRAG_path)
            
            from realtime_performance_tracker import get_performance_tracker
            
            # Get the global performance tracker
            tracker = get_performance_tracker()
            
            # Get current performance data
            performance_data = tracker.get_current_performance_data()
            
            return jsonify({
                'success': True,
                'data': performance_data,
                'timestamp': time.time()
            })
            
        except Exception as e:
            logger.error(f"Error getting real-time vector data: {e}")
            return jsonify({
                'success': False,
                'error': str(e),
                'data': {
                    'summary': {
                        'total_vectors': 0,
                        'active_workflows': 0,
                        'active_operations': 0,
                        'avg_throughput': 0
                    },
                    'active_operations': [],
                    'embedding_progress': {},
                    'vector_storage_progress': {}
                }
            }), 500
    
    @routes.route('/api/vector-monitoring/active-operations', methods=['GET'])
    def get_active_operations():
        """Get currently active vector operations."""
        try:
            import sys
            import os
            
            # Add AutoRAG to path
            AutoRAG_path = os.path.join(os.path.dirname(__file__), '..', '..', '..', 'AutoRAG')
            if AutoRAG_path not in sys.path:
                sys.path.append(AutoRAG_path)
            
            from realtime_performance_tracker import get_performance_tracker
            
            tracker = get_performance_tracker()
            active_ops = tracker.get_active_operations()
            
            return jsonify({
                'success': True,
                'active_operations': active_ops,
                'count': len(active_ops)
            })
            
        except Exception as e:
            logger.error(f"Error getting active operations: {e}")
            return jsonify({
                'success': False,
                'error': str(e),
                'active_operations': []
            }), 500
    
    @routes.route('/api/vector-monitoring/embedding-progress/<workflow_id>', methods=['GET'])
    def get_embedding_progress(workflow_id):
        """Get embedding generation progress for a specific workflow."""
        try:
            import sys
            import os
            
            # Add AutoRAG to path
            AutoRAG_path = os.path.join(os.path.dirname(__file__), '..', '..', '..', 'AutoRAG')
            if AutoRAG_path not in sys.path:
                sys.path.append(AutoRAG_path)
            
            from realtime_performance_tracker import get_performance_tracker
            
            tracker = get_performance_tracker()
            progress = tracker.get_embedding_progress(workflow_id)
            
            return jsonify({
                'success': True,
                'workflow_id': workflow_id,
                'embedding_progress': progress
            })
            
        except Exception as e:
            logger.error(f"Error getting embedding progress: {e}")
            return jsonify({
                'success': False,
                'error': str(e),
                'embedding_progress': {}
            }), 500

    # Flush logs immediately (no periodic flushing in synchronous version)
    flush_logs()
    
    return routes